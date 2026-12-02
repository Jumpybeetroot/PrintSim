# Dual-Ouroboros FOC & Belt-Counter Hardware/Software Roadmap

> **Purpose:** Self-contained engineering summary and agent handoff document covering stepper selection for a 4-channel **Dual-Ouroboros (TMC4671 48 V FOC)** machine, belt-stretch & toolhead tracking methods, PrintSim-simulated print-quality acceleration targets, and the PrintSim codebase hooks added so any future agent can resume immediately.
>
> **Date:** 2026-12-02 · **Status:** Simulated in PrintSim (physics + Kalico `kalico_usable_accel.py`). **Every acceleration and frequency figure in this document is a simulation output; none has been measured on hardware.** Read §6 (Known Gaps) before quoting the upgrade figures.

---

## 1. Reference Target Machine (Live Studio Spec Snapshot)

**Reference spec: [`docs/dual_ouroboros_reference_spec.yaml`](dual_ouroboros_reference_spec.yaml)** (`Siboor Voron Trident June CNC AWD (300)`, pulled from the live Studio on 2026-12-02 19:56 UTC). It differs a lot from the checked-in `examples/siboor_voron_trident_awd_300.yaml`. Every §1, §4 and §7 number was re-run from this file with `evaluate_printer` at bed centre on 2026-12-02, again after PrintSim's bed-spread default moved to ±5% (§4 Bed-Spread Sensitivity), and reproduces exactly; `uv run printsim evaluate docs/dual_ouroboros_reference_spec.yaml` shows the §1 baseline. (Studio's own panel evaluates slightly differently, e.g. a 73.2 Hz fundamental and 172.37 Hz X.)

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
  - **Hardware check:** compare a bed-mounted and a toolhead-mounted ADXL. If a ~74 Hz peak appears between nozzle and bed, the X shaper and acceleration figures here are optimistic.

---

## 2. Stepper Selection for Dual Ouroboros (48 V TMC4671 FOC)

Each **Ouroboros** board provides 2× TMC4671 FOC channels, requiring an **incremental ABZ encoder** on every motor shaft: high-resolution optical (1000–4000 PPR), or a magnetic encoder used through its ABZ output. The TMC4671 Klipper plugin lists ABZ/AB and digital Hall encoders only, not SPI magnetic encoders. Integrated FOC servos (e.g., JMC iHSV57, WD DRIVE STP-42-47-60) have built-in drivers and do **not** pair with Ouroboros.

> **Board ratings (partly sourced):** retail listings (West3D, DREMC; §7 sources) give up to **15 A peak per motor (30 A total)**, an STM32H723 MCU and built-in brake resistors, so every NEMA 17 motor below is limited by its own winding rating, not the board's peak current.
> - **Not confirmed:** the commonly quoted **24–48 V DC** input range, the heatsink and MOSFET temperature-sensor details, and the continuous per-channel current. The docs.isiks.tech pages cited for them earlier return 404 (checked 2026-12-02).
> - **Encoders:** the `andrewmcgr/tmc-4671` Klipper plugin (beta) lists ABZ/AB incremental and digital Hall encoders.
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
   - **Modelling caveat:** PrintSim represents this with the same `gantry.smart_idler_encoder` flag and the same constants as the Smart Idler pod (1.5% map-residual cap, 0.5 large-deflection scale). Treating the two sensors as equivalent is an **unvalidated assumption**.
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
| **2. + AWD Diff Encoder Telemetry (±1.5%) + Load-Cell (\$18)** | **59,900 mm/s²** | **186,800 mm/s²** | **+52%** | **Exploratory** — the gain comes almost entirely from the unsourced 1.5% / 2.0% residual caps and 0.5 large-deflection scale (§6) |
| **3. 12 mm Fiberglass GT2 (85 N) ± Kalico Map (±3%)** | **46.5k** stock / **57.1k** mapped | **96.6k** stock / **146.5k** mapped | **+18% stock / +45% mapped** | **High (stock) / Medium (mapped)** — the stock figure is pure mechanical belt stiffness and needs no new firmware; the mapped figure carries Step 1's firmware caveat |
| **4. 12 mm GT2 + AWD Diff Telemetry (±1.5%) + Load-Cell** | **70,600 mm/s²** | **203,600 mm/s²** | **+80%** | **Exploratory** — same unsourced caps as Step 2; the likely ceiling before PA lag & cooling dominate |
| **5. [Next-Wave FW] Step 2 + `pin_rotor_ff` (unbuilt)** | **66,700 mm/s²** *(9 mm)* | **220,800 mm/s²** | **+70%** (+11% over Step 2) | **Exploratory** — software-only recoil cancellation (not yet built in Kalico); half its theoretical bound is credited |

**How each step is set** (all re-run from the reference spec on 2026-12-02; usable acceleration is `kalico_usable_accel.{x,y}.usable_accel_expected_mm_s2`, stock is `modal_fea.shaper_{x,y}.max_accel_mm_s2`):
- **Step 1** (= Studio "Built preset 1"): `kinematics.foc_ff_source: host_table`, `belt_freq_map: true`, `smoother_window_belt_periods: auto`, `awd_sync_mode: position_equalizer`, `awd_equalizer_bw_hz: 2.0`; `belt_freq_map_residual_spread_pct` 3 or 5.
- **Step 2:** Step 1 + `gantry.smart_idler_encoder: true` + `gantry.load_cell_tensioner: true`.
- **Step 3:** `gantry.belt.type: gt2_12mm`, `pretension_n: 85`, with or without Step 1.
- **Step 4:** Step 3 + Step 1 + both sensors. **Step 5:** Step 2 + `kinematics.pin_rotor_ff: true`.
- **Re-run after the ±5% sync (2026-12-02):** every Y figure and every stock figure is unchanged.
  - In every step, Y with a map is set by the whole-chain figure, which sits below the fine-detail one (Step 1: 48,412 against 57,193, limited by corner rounding). The sync did not change the whole-chain figure on this spec.
  - In every step, X with a map is set by the fine-detail figure (Step 1: 133,917 against a whole-chain 145,851). That figure is now read from Kalico's ±5% tables as well as its ±12.3% ones, and X's ±4.0% workspace spread sits nearest the ±5% table.
  - So X figures with a map fell by 0.8% to 2.4% (most by 2.3–2.4%), and rose by 3% to 6% for Steps 2, 4 and 5.
- **"Stock" under FOC settings:** Step 1's settings shift the stock shaper slightly (Y 112.5 Hz / 39,200, X 175.8 Hz / 91,100). The "stock" columns of the §7 lever table (46.6k Y / 99.3k X for 12 mm belts) and the 63.8k steel-core figure in What to Skip use those settings; the as-built stock figures (39,300 / 89,700 here, 46,500 / 96,600 for 12 mm belts, 62,500 Y for steel core) do not.

### Bed-Spread Sensitivity (Affects Steps 1–5)

Usable acceleration with a map depends on how much the belt frequency varies across an unmapped bed (the "bed spread", `kinematics.belt_freq_bed_spread`). The reference spec uses `workspace`, which takes it from PrintSim's workspace frequency map: ±4.0% X / ±4.4% Y. That map is a structural-frequency heuristic, not a belt model (§7 idea 5). Re-running Step 1 with other spreads:

| Bed spread used | Source | Step 1 Y (±5% → ±3% map) | Step 1 X (±5% → ±3% map) |
| :--- | :--- | :---: | :---: |
| ±4.0% X / ±4.4% Y | `workspace` (spec default) | 42,454 → 48,412 | 117,974 → 133,917 |
| ±5.0% X / ±5.2% Y | belt-span drive stiffness model (§7 idea 5) | 40,846 → 51,430 | 101,941 → 135,830 |
| ±5% | `fixed`, PrintSim's `belt_freq_bed_spread_pct` default since 2026-12-02 (Kalico's local branch: 2026-11-30) | 40,729 → 50,568 | 101,941 → 135,830 |
| ±12.3% | `fixed`, the default until 2026-12-02 | 54,762 → 76,048 | 101,941 → 145,851 |

With the new ±5% default, a ±2% map gives Step 1 58,800 Y / 173,300 X. On X, the ±3% map figure climbs from 135,830 at ±5% and 138,199 at ±5.2% to 145,851 at ±6.4%, and stays there at ±12.3%: 145,851 is X's whole-chain figure, which caps the fine-detail one.

- A ±5% map adds almost nothing at any of these spreads except the old ±12.3%, so Step 1's lower bound is effectively "no map":
  - With the `workspace` spread (4.4% on Y) the map is wider than the bed spread, and at the new ±5% default it is the same width. Either way it is treated as not used.
  - On the belt-span spread (5.2% on Y) it is used, but is only slightly narrower than the bed spread.
  - Those lower bounds (40.7k–42.5k Y) sit 4–8% above stock. Almost all of that gain comes from the rest of Step 1, not from the map.
- A wider assumed spread raises the mapped figures, because the stock-MZV ringing budget the map is compared against is then looser. The ±3% map result swings from 48.4k (workspace) through 50.6k (new ±5% default) and 51.4k (belt span) to 76.0k (old ±12.3% default) on Y depending on this one assumption. The new default and the belt-span model now agree to within 2%.
- **Default changed to ±5% (resolved 2026-12-02):** the old ±12.3% `fixed` default came from a belt-only estimate with shorter fixed runs and was described as a corner-to-centre shift, while the workspace spread is $(f_{max} - f_{min}) / (f_{max} + f_{min})$. On this spec, the belt-span model's corner-to-centre rise of +9.5–9.9% (full drive) to +12.5% (belt alone) is only ±5.0–6.4% in that form (§7 idea 5). Kalico moved its defaults to ±5% on 2026-11-30, on the local `feat/awd-equalizer-and-flatness` branch (710e9bb6). Its basis is PrintSim's belt-branch model for a generic 300 mm CoreXY: about ±3.5% AWD open-loop, ±4.4% AWD FOC with the rotor held, ±5.5% belt only and ±2% 2WD. That ±5.5% belt-only figure is for a different machine from this spec's ±6.4%. PrintSim followed on 2026-12-02 (`belt_freq_bed_spread_pct` 12.3 → 5.0, audit B-31). No measured bed map backs either figure.
- §7 idea 1's 5×5 measurement also measures the real bed spread, which settles this.

### What to Skip on This Specific Machine
Compared against the Step 1 mapped figures (134k X / 48.4k Y):
- **Skip Bolt-On TMD:** a 25 g TMD tuned to the belt mode (`tmd_target: belt_mode`) on this 130 g CNC toolhead drops accel (`X: 134k → 101k`, `Y: 48.4k → 41.2k`). Tuned to the second mode (`second_mode`, the target this spec sets; the schema default is `belt_mode`), the penalty is smaller (`X: 134k → 125k`, `Y: 48.4k → 46.3k`) but still a loss.
- **Skip MGN9 → MGN12 on Y:** Extra Y carriage block mass drops Y accel (`48.4k → 44.4k`).
- **Avoid 9 mm Steel-Core GT2 on 20T pulleys:** High simulated stiffness (`62.5k` stock as built, `63.8k` under Step 1's FOC settings, `76.8k` mapped), but steel cords fatigue-fracture on tight 20T bend radii (requires 30T–36T pulleys).

### Recommended Realistic Targets
- **Keep 9 mm belts:** **42,500–48,400 mm/s² on Y** (118k–134k on X) with `host_table` + `[belt_frequency_map]` + `AWD Equalizer (2 Hz)` (Step 1), on the spec's `workspace` bed spread; 40,800–51,400 on the belt-span spread and 40,700–50,600 on the new ±5% default (see Bed-Spread Sensitivity). Adding the AWD telemetry + \$18 load-cell tensioner simulates to ~60k Y (Step 2), but that figure is exploratory. The load-cell tensioner alone has not been simulated as its own scenario.
- **Upgrade to 12 mm fiberglass belts (85 N):** **~46,500 mm/s² on Y simulated on stock MZV** (no new firmware), **~57,000 mm/s² on Y** with the Kalico belt map (Step 3), and ~70,600 mm/s² with telemetry + load-cell (Step 4, exploratory).

---

## 5. PrintSim Implementation Map (For Future Agents)

All bolt-on belt-counter upgrades are implemented as first-class fields, physics models, BOM items, tests, and Studio UI controls:

### Schema Fields (`src/printsim/schema/printer.py`)
- `gantry.smart_idler_encoder: bool = False` — Smart Idler pod (2WD/open-loop) **or**, on AWD FOC, AWD Differential Encoder Telemetry (\$0 hardware, no BOM line). One flag stands for two different sensors with the same constants; see §3.2.
- `gantry.load_cell_tensioner: bool = False` — Caps `PrinterSpec.effective_belt_tension_mismatch_pct` at `<= 1.0%` and caps map residual at `<= 2.0%`.
- `gantry.linear_axis_encoders: bool = False` — Adds +20 g readhead mass per axis; caps map residual at `<= 1.2%` (Cartesian/Box Cartesian FOC) or `<= 2.0%` (CoreXY).
- `toolhead.tmd_mass_g: float = 0.0` & `toolhead.tmd_target: Literal["belt_mode", "second_mode"] = "belt_mode"` — Den Hartog TMD absorber mass and target mode.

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
5. **Firmware (`kalico`, next-wave):** Prototype **`pin_rotor_ff`** (rotor recoil cancellation). Its theoretical bound is about +11% frequency / +23% accel (removing the motor's whole compliance share); PrintSim credits half of that, which is the +11% accel of Step 5 over Step 2.

---

## 6. Known Gaps & Open Questions

- **Unsourced constants drive the biggest gains.** Steps 2 and 4 rest on the 1.5% / 2.0% / 1.2% map-residual caps and the 0.5 large-deflection scale in `kalico_features.py`. Until these are measured (§5 milestone 1, §7 ideas 1 and 4), treat those steps as exploratory. They are now logged as exploratory in `docs/MODEL_CONFIDENCE_AND_REFERENCES.md` and `build_model_confidence_audit()` (`src/printsim/schema/overrides.py`).
- **AWD differential telemetry ≠ Smart Idler pod.** See §3.2: it observes the inter-motor span and torque share, not the toolhead-side spans, yet shares the pod's constants.
- **Load-cell → map-residual link** (§3.4) has no stated mechanism.
- **TMD detuning across the bed** (§3.7) is not modelled.
- **Kalico FOC feed-forward is local only.** A public beta Klipper plugin for the TMC4671 exists (`andrewmcgr/tmc-4671`, which already has an Ouroboros current-sense setting). The `host_table` feed-forward and belt map exist only in the local Kalico branch; upstream Kalico `main` had no TMC4671 driver module when the PrintDB FOC reference was written (`PrintDB/data/references/electromechanical/foc-closed-loop-stepper-servo-control.md`).
- **Board ratings partly unconfirmed** (§2): 15 A peak/motor (30 A total) comes from retail listings. The 24–48 V input range and continuous per-channel current are unconfirmed, because the docs.isiks.tech pages cited for them return 404 (checked 2026-12-02).
- **Ouroboros motor PrintDB source still broken:** `PrintDB/data/components/motors/isik-tech-ouroboros-encstp.yaml` was repointed on 2026-12-02 to `https://docs.isiks.tech/Ouroboros/Ouroboros-Stepper.pdf` (and given `shaft_length_mm: 45.0`), but that URL returns 404 (checked 2026-12-02), so the record still lacks a working datasheet link. That edit is uncommitted in the shared PrintDB folder.
- **Reference spec saved (resolved 2026-12-02):** `docs/dual_ouroboros_reference_spec.yaml`. All §1, §4 and §7 figures re-run from it and match. The earlier §1 vs. §7 "stock" mismatch was a labelling issue, not spec drift: the §7 table's stock columns include Step 1's FOC settings (§4, "How each step is set").
- **The workspace frequency map is not a belt map, yet it sets the bed spread** (§4 Bed-Spread Sensitivity, §7 idea 5): `compute_workspace_frf_map` (`fea/mechatronics.py`) varies each axis's structural frequency with hand-set factors, and the reference spec takes its bed spread from it (`belt_freq_bed_spread: workspace`). Step 1's Y figure moves from 48.4k to 51.4k on the belt-span spread, 50.6k on PrintSim's new fixed ±5% default and 76.0k on the old ±12.3% one. The old default was about 2× too wide for its formula; PrintSim and Kalico now both default to ±5% (§4), but no measured bed map backs it yet (§7 idea 1).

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

4. **Online belt-stiffness identification from torque current** (replaces AWD Differential Encoder Telemetry, §3.2). The host feedforward table (`tmc4671_ff_table.py`) already predicts motor torque from a two-mass model; the gap between that prediction and the measured TMC4671 torque current carries the real belt force. A recursive least-squares fit with a forgetting factor can track belt stiffness per bed position during ordinary prints, auto-update `[belt_frequency_map]`, and flag creep or skips. Published precedent: RLS identification of tooth-belt drives whose resonances shift with cart position (IEEE 6910904), online dual-inertia stiffness identification (Energies 2024), and commercial drives (Mitsubishi MR-JE, Panasonic A6) that identify inertia online. **Blocker:** Kalico can read `PID_TORQUE_FLUX_ACTUAL` through `DUMP_TMC` but has no streamed capture during moves; a bulk-sensor-style capture is the first piece to build.
5. **Physics-shaped belt map.** `[belt_frequency_map]` interpolates linearly between grid points. PrintSim already computes each free belt span's length versus position (`compute_drive_stiffness_details_n_per_m`).
   - **Idea:** fit 2–3 parameters of that span-length model (belt $EA$ scale, effective moving mass) to the measured points instead of interpolating linearly. It should need fewer measurements and be more accurate near the corners. Closest precedent: Edoimioya, Chou & Okwudire's delta-printer work, which combines a few measured frequency responses with analytic rigid-body dynamics and runs up to 23× faster than a full position-dependent model.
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

9. **Board current is not the limit.** Retail listings give up to **15 A peak per motor (30 A total)**, an STM32H723 and built-in brake resistors (§2). The 24–48 V input range and continuous per-channel current are still unconfirmed: the docs.isiks.tech pages cited for them return 404.
10. **Linear encoders are an accuracy upgrade, not an acceleration one.** CoreXY's $A = X + Y$, $B = X - Y$ is a fixed linear map, so each motor can get its own outer loop from transformed scale readings; a custom MIMO controller is not strictly needed (§3.6 updated). The binding limit is different: an outer loop closed through the belt must stay well below the belt mode (111 Hz on Y), so it corrects slow errors (stretch, pitch, eccentricity) but cannot remove ringing.
11. **Park active damping and the bolt-on TMD for this machine.** Acceleration-feedback damping is proven on belt-driven systems (belt-driven camera, gimbal mirror), but it needs a ~4 kHz loop with under ~0.78 ms delay that a Beacon over USB/CAN cannot provide, and PrintSim already finds no gain in recommended acceleration. The TMD costs acceleration on this 130 g toolhead (§4).

**PrintSim follow-up:** split `gantry.smart_idler_encoder` into a separate AWD-telemetry flag and give it no map-residual credit until idea 1 or 4 produces a measured value.

### Sources
- Ouroboros board & stepper: [andrewmcgr/tmc-4671 (Klipper plugin, beta; encoder types and peak `run_current`)](https://github.com/andrewmcgr/tmc-4671), [Isik's Tech Ouroboros docs](https://docs.isiks.tech/Ouroboros/mount/wiring) and [Ouroboros-Stepper.pdf](https://docs.isiks.tech/Ouroboros/Ouroboros-Stepper.pdf) (**both return 404 as of 2026-12-02**; the docs.isiks.tech root page loads), [xbst/Ouroboros-CAD](https://github.com/xbst/Ouroboros-CAD), [West3D listing](https://west3d.com/products/ouroboros-tmc4671-stepper-servo-controller), [DREMC listing](https://store.dremc.com.au/products/ouroboros-tmc4671-stepper-servo-controller-by-isiks-tech)
- Beacon accelerometer: [docs.beacon3d.com/accel](https://docs.beacon3d.com/accel/), [docs.beacon3d.com/revh](https://docs.beacon3d.com/revh/)
- Position-dependent compensation: [Edoimioya, Chou & Okwudire, delta printer with position-varying dynamics (arXiv 2209.06791)](https://arxiv.org/abs/2209.06791v1), [H-frame racking compensation with filtered B-splines (arXiv 2105.09878)](https://ar5iv.arxiv.org/html/2105.09878)
- Online identification and observers: [Recursive identification of linear tooth belt-drive system (IEEE 6910904)](https://ieeexplore.ieee.org/document/6910904), [Online identification of dual-inertia servo parameters (Energies)](https://www.mdpi.com/1996-1073/18/1/79), [Two-mass drive load estimation (Springer)](https://link.springer.com/10.1007/s44245-024-00036-9), [EKF state estimation for two-mass drives (Bull. Pol. Acad. Sci.)](https://journals.pan.pl//Content/111724/PDF/(54-3)315.pdf)
- Dual-loop and CoreXY: [Dual-loop servo control (Motion Control Tips)](https://www.motioncontroltips.com/what-is-dual-loop-control-for-servo-systems-and-when-is-it-used), [Duet3D forum: CoreXY with linear encoders](https://forum.duet3d.com/post/103206)
- Belt tension: [Belt tensioning by frequency (JLCMC)](https://jlcmc.com/blog/belt-tensioning), [Timing-belt tension sensing patent US 9506825](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9506825)
- Acceleration-feedback damping: [Belt-driven camera with MEMS accelerometer (Padova)](https://automatica.dei.unipd.it/old/tl_files/utenti/angelocenedese/PAPERS/ifacvibration.pdf), [Belt-driven mirror active damper patent US 6137254](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6137254)

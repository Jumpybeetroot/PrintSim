# Monolith Community Empirical Engineering Benchmarks

Read-only community test data compiled from the **Monolith** Discord server (`#panels-and-frame`, `#monolith-builds`, `#updates`, `#making-it-work`, `#printed-gantry`, `#sheet-metal-gantry`) to calibrate PrintSim's structural panel, AWD belt, stepper motor, and input-shaper physics models against real-world builds.

## 1. Structural Panels — Materials, Mounting & Measured Gains
- **Consensus Sweet Spot:** **4 mm – 5 mm (3/16") Aluminum 5052-H32** laser-cut panels bolted rigidly directly to the extrusion T-slots (**no compressible foam gasket** between structural panels and extrusions, as foam decouples shear transfer).
- **Fixed Gantry Advantage (Voron Trident):** Side panels bolt directly across the fixed upper gantry beams and act as linear rail backers (`MegaMooks`, `Alx`).
- **Measured Before/After Input Shaper Gains (`Yak`, pinned in `#panels-and-frame`):**
  - Bare frame → Deck + Top + Back panels: **+5%** IS frequency
  - Adding 1 side panel: **+16%** total gain
  - Both side panels + all others: **+19%** total gain (side panels dominate Y-axis racking stiffness)
- **Material Comparison from Real Builds:**
  - **5 mm Al 5052-H32 ≈ 3 mm Mild/304 Steel** in stiffness, at **~half the weight** (~6 kg vs ~11 kg per panel). Mild steel also often arrives non-flat and can pull frames out of square.
  - **Thin ACM (3 mm):** Widely noted as offering minimal frame stiffening compared to 4–5 mm solid aluminum (*"doesn't do anything but stop air"* unless thick/composite).
  - **Polycarbonate / Acrylic:** Unsuitable for structural shear in heated chambers (PC loses ~50% strength by 65°C and has ~3× the CTE of aluminum; thin sheets drum noisily).

## 2. Belts, Tensions & Core Material Tests
- **Real 150 mm Pluck Frequencies:**
  - Standard 9 mm EPDM: **~190 Hz**
  - High-tension 9–10 mm AWD: **217–285 Hz** (`CloakedWayne`: 257–283 Hz ≈ 20 lbf / ~89 N on 10 mm belts)
- **Matched-Tension Core Shootout (`CloakedWayne` — *Road to 50k*, ~20 lbf on 10 mm belts):**
  - Gates GT2 EPDM (Fiberglass): **113.8 Hz** ZV (@ 283 Hz pluck)
  - Gates GT3 2MGT: **110.6 Hz** ZV (@ 257 Hz pluck)
  - Rubber + Aramid (Kevlar) 2GT: **119.4 Hz** ZV (@ 266 Hz pluck) (~+5% higher resonance than fiberglass at matched tension)
  - TPU + Kevlar 2GT: **120.4 Hz** ZV (@ 277 Hz pluck), but **loses tension at 60–70°C** chamber temps
  - **Steel-Core Belts:** Strongly avoided on 20T pulleys/idlers due to tight bend radius and rapid fatigue fracture.
- **Controlled Same-Machine Belt-Path & Motor Tests (`CloakedWayne`, `#updates`, 300 mm testbed: 4040/2040 frame, Carbonara, `LDO 2504 S45R` @ 36 V, `10 mm` Gates EPDM @ `~20 lbf`, Beacon, room temp):**
  - **AWD vs 2WD, same machine and day (`2025-07-10`, `2.5 A`):** AWD X ZV **`178.6 Hz`** / MZV `178.4 Hz`, Y ZV **`114.4 Hz`** / MZV `117.4 Hz`; 2WD X ZV **`129.0 Hz`** / MZV `127.8 Hz`, Y ZV **`83.2 Hz`** / MZV `84.6 Hz`. Frequency ratio **`1.38`** on both axes ("average driven belt length is just a tad over 2x compared to AWD … 90+% scaling").
  - **Stepper run-current sweep, AWD Y axis (`2025-08-12`):** ZV / MZV **`97.4 / 98.8 Hz`** @ `1.0 A`, **`104.0 / 105.4`** @ `1.5 A`, **`107.6 / 111.0`** @ `2.0 A`, **`110.4 / 113.8`** @ `2.5 A`, **`111.6 / 115.6`** @ `2.8 A`. `1/f²` is linear in `1/I`; the motor magnetic spring is about `19%` of Y compliance at `2.5 A`.
  - **Notes from the same author:** catalogue belt stiffness is too low to reach measured frequencies even with everything else rigid; input-shaper performance scales about linearly with belt width for otherwise identical belts; branch stiffness varies more across the bed in AWD because the toolhead gets closer to the steppers; EPDM belts are stiffest when new.
  - Used in PrintSim to correct the 2WD CoreXY belt routing (two about-equal perimeter branches) and to set the Gates fiberglass dynamic belt ratio to `1.85` (`docs/physics/07_mounting_and_belt_refinements.md` §5.2).

## 3. Motors, Drivers & Failure Modes
- **48V + TMC5160 / BTT Kraken:** Standard AWD setup with **LDO 42STH48-2504AH (S45R)** (~2.5 A @ 48V) or **Kraken steppers** (~1.8–2.0 A @ 48V); long 42–45 mm shafts required for double-shear 9 mm stacks.
- **Printed Mount Creep:** Standard ABS/ASA and even annealed PA-CF creep under sustained high belt tension; builders step up to **annealed PPA-CF/GF, PPS-CF/GF, PET-CF**, or **CNC/SLM aluminum**.
- **Shake&Tune / Klipper Notes:** Stock Klipper caps shaper calibration at 150 Hz (stiff AWD builds use dynamic >150 Hz scans); Shake&Tune had a known `peak / sqrt(2)` vs `peak / 2` PSD damping-ratio quirk.

## 4. Measured Real-World Input Shaper Benchmarks

| Build | Frame | Drive & Belts | Gantry / Panels | Measured X Shaper | Measured Y Shaper |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Hanarius** (VT 250) | 2020 Trident 250 | 2WD, 6 mm | Printed Monolith | MZV @ **86.8 Hz** (≤22k) | MZV @ **56.8 Hz** (≤9.4k) |
| **onewayne** (Doomish) | 4040+2020 Trident | AWD, 9 mm | Printed Monolith, 2020 X-beam (measured 2025-04-06 before 4 mm Al panels) | Klipper recommended ZV @ **96.6 Hz** (36.4k); MZV @ 100.4 Hz (29.7k) | Klipper recommended ZV @ **65.0 Hz** (16.5k); MZV @ 67.0 Hz (13.2k) |
| **Stas_Robotmaker** (HM350) | 3030 350³ | 2WD, 9 mm @ 190 Hz | Laser-cut gantry | MZV (~27k) | `smooth_zv` (~9k) |
| **Beattune** | Stiff CoreXY | AWD, 9–10 mm (217–285 Hz) | Kalico >150 Hz scan | Raw **~136 Hz** (46k) | Raw **~83 Hz** |
| **CloakedWayne** (300mm) | Stiff 300mm | AWD, 10 mm | Monolith testbed | MZV @ **175 Hz** | ZV @ **115 Hz** |
| **dderg** (VT 300 AWD) | 4040 Trident 300 | AWD, 12 mm, 48V 5160Plus | K3Z SLM milled gantry | `smooth_mzv` @ **186 Hz** (50k) | `smooth_zv` @ **122 Hz** (50k; logged as `ZV` in `shaper_benchmarks.yaml`) |
| **Nef / zyglotop** (VT 250 AWD, 2026-08-17) | 2020 Trident 250 | AWD, 9–10 mm @ 225 Hz, Excit3d Max 48 V @ 3.0 A | Sheet-metal AWD joints, 2020 X-beam + Airtac 12 mm, Sphinx + CHC XL, ADXL on Beacon | MZV @ **129.4 Hz** (49.1k) | MZV @ **87.8 Hz** (22.5k), 2nd peak 125.5 Hz |

**Key Calibration Rule of Thumb:** Across real CoreXY builds, **X resonance is consistently ~1.4×–1.6× higher than Y resonance** (toolhead-only mass vs full X-beam + rail + carriage mass), and **side structural panels (4–5 mm Al 5052 or 3 mm steel)** provide ~+16–19% real-world IS frequency gain.

## 5. Scale-Measured CNC AWD XY-Joint & Moving Mass Benchmarks (0.1 g Scale)
Source: `#updates` — *"The XY-Joint Weigh-In - The Road to 50k"* & *"A 750g Comparison"* (`CloakedWayne`, `#ldo-gantry-kits`, `#monolith-builds`):

| Component / Assembly | Configuration | Each (g) | Pair (g) |
| :--- | :--- | :---: | :---: |
| **LDO MGN9H carriage** | Bare block (no fasteners) | 25.2 | 50.4 |
| **LDO MGN12H carriage** | Bare block (no fasteners) | 48.3 | 96.6 |
| **LDO Monolith CNC 6061 XY-Joint** | Assembled w/ stock live-shaft idlers (minus X-beam fasteners) | 75.9 | **151.8** |
| **LDO CNC XY-Joint + MGN9H** | Dressed pair (add ~8 g X-beam fasteners → ~210 g) | 101.1 | **202.2** |
| **LDO CNC XY-Joint + MGN12H** | Dressed pair (add ~8 g X-beam fasteners → **~256 g**) | 124.2 | **248.4** |
| **SLM Al MGN12H XY-Joint + MGN12H** | Steel hardware (minus X-beam fasteners) | 96.2 | **192.4** |
| **dderg Milled XY-Joint (bare)** | Ti hardware + hollow Ti live-shaft, no X-beam fasteners | 42.1 | 84.2 |
| **dderg Milled XY-Joint (bare)** | Ti hardware + LDO steel live-shaft, no X-beam fasteners | 45.4 | 90.8 |
| **dderg Lightweight Milled + MGN9H** | Ti hardware + hollow Ti live-shaft (−67.6 g/pair vs. LDO) | 67.3 | **134.6** |
| **dderg Lightweight Milled + MGN9H** | Ti hardware + LDO steel live-shaft (45.4 + 25.2 g, summed, not weighed together) | 70.6 | 141.2 |
| **Carbonara 350 mm CF X-Beam** | Bare 350 mm CF beam (`Eric Zimmerman`, 0.01 g scale) | 84.3 | — |
| **Complete LDO CNC AWD Moving Y-Gantry** | 300 mm AWD, LDO CNC + Carbonara + Monolith TH (`CloakedWayne`) | **~750 g** | *(~682 g w/ dderg XY-joints)* |

### dderg's milled XY-joints (`gantry.xy_joints`)

Source: `#user-projects` thread **`dderg's milled xy joints`** ([opening post, 2026-02-06](https://discord.com/channels/1227971059764953230/1469242646307536967/1469242646307536967)) and `#updates` — [*The XY-Joint Weigh-In*](https://discord.com/channels/1227971059764953230/1333846047071539324/1539714719240167434), [*The First Results with Dderg XY-Joints*](https://discord.com/channels/1227971059764953230/1333846047071539324/1569453747724230696) (`CloakedWayne`). Local capture (untracked): `data/touchstones/discord_captures/20261128_dderg_milled_xy_joints.json`.

- **What they are**: lightweight XY-joints milled from EN AW-6082 aluminium (7075 trialled) for the Monolith gantry, offered for MGN9 or MGN12 Y carriages and 9/10 mm or 12 mm belts, with 5 mm M3-threaded shafts. The bearing stack is exactly belt width (three bearings back to back, no spacers), bores are a clearance fit, and the 9/10 mm version does not take W5 bearings.
- **Maker guidance** (`dderg`): MGN12 is [not recommended](https://discord.com/channels/1227971059764953230/1469242646307536967/1567663178991538299) ("I tried it and it's slower"); hollow aluminium shafts are [recommended](https://discord.com/channels/1227971059764953230/1469242646307536967/1559190774120452277) over the steel LDO ones; the part is ["not designed for torsional loads, so your toolhead should be balanced to benefit from it"](https://discord.com/channels/1227971059764953230/1469242646307536967/1571838138391855165).
- **Measured effect** (`CloakedWayne`, same 300 mm machine): 67.6 g per pair lighter than the LDO CNC joints on MGN9H (dderg's own estimate: [60–70 g](https://discord.com/channels/1227971059764953230/1469242646307536967/1534484279797481512)); about 682 g vs about 750 g moving mass, about **11.3 % more recommended ZV acceleration**. They need more care in alignment than the LDO or SLM joints, and do not clean up a graph that is already messy with the LDO joints.
- **Availability**: about 100–120 USD per set, first batch of about 9 sets in November 2026, files sent on request; the full assembly CAD is not published yet.
- **In PrintSim**: selectable as **XY-Joints** on the Monolith × LDO CNC kits (`dderg_milled_mgn9h_ti` 142.2 g dressed, `dderg_milled_mgn9h_ldo_shaft` 148.8 g dressed, both including 7.6 g X-beam fasteners). Only the MGN9 9/10 mm build has been weighed, so the MGN12 and 12 mm versions are not offered. With no CAD or stiffness data the XY station keeps the LDO joint's stiffness as a stand-in.

## 6. Carbonara Carbon Fiber X-Beam & Two-Wall Clamped Internal Inserts
Source: `#user-projects` thread **`[Read pins] Carbonara questions and help`** (`Brazuka`, `CloakedWayne`, `Scarecrow`, `Denald`, `HVFDesigns`, `Ingstronmentalist`, `Panzarkatten`, `count_mm`, `dderg`):

- **Tube Geometry, Manufacturer & Thermal Spec:**
  - **Manufacturer**: Gen 1 Carbonara was co-developed by **Brazuka** and **Carbontime** (higher-QC flat-wall 2 mm spec vs generic older Carbontime 1.5 mm "noodle" tubes); **Carbonara Gen 2** (`10–11/2026`) moved to a **new manufacturer** targeting even higher temperature capability.
  - **Exact CAD geometry (`Carbonara_assembly_v7.STEP`, `github.com/Brazuka-1/Carbonara_CF_tube`):** **20 × 20 mm OD**, **16 × 16 mm ID**, **2.0 mm nominal wall** (`144.0 mm²` nominal solid cross-section; measured user variance `1.75–1.90 mm`, matching `Eric Zimmerman`'s `64.7 / 74.5 / 84.3 g` at `330 / 380 / 430 mm` = `196.1 g/m`; `~58.8%` lighter than bare 2020 Al extrusion at `~476 g/m`).
  - **Quantitative Thermal Torsion Bench Test (`The_Adeo`, `monolith-gantry-updates.zen3d.eu`, Test Logs 1 & 2, `4/14/25` & `5/30/25`):**
    - Prototype resin datasheet: **`125 °C` onset $T_g$** (rated `90 °C` continuous chamber / `110 °C` short-term; endurance tested `800 hrs` at `500–1300 mm/s`, `50k–100k mm/s²`, `80 °C` chamber).
    - Quantitative torsion test (`20 cm` sample, `6 kg @ 17 cm` ≈ `10.0 N·m` off-axis load): **`+2.4°` at Ambient**, **`+2.4°` after 10 hours at `100 °C`** (`100%` stiffness retention!), and **`+2.6°` after 2 hours at `110 °C`** (`92.3%` stiffness retention!).
  - **Fiber layup note:** Smooth 3K carbon fiber exterior; exact fiber grade & ply angles remain proprietary/undisclosed in the thread and README.
- **Two-Wall Clamped Internal Printed Inserts (`cf_rail_mounting = "two_wall_clamped_inserts"`):**
  - **Why single-wall bare CF fails:** Bolting a linear rail through only one thin CF wall causes inward wall bowing/oil-canning under roll moments and rapid nut pull-through as resin softens (`CloakedWayne`: *"only using one wall for rail mounting will make this worse than a 2020"*, *"A single wall mounting should always fail at a lower temp"*).
  - **Exact `Carbonara_assembly_v7.STEP` mounting architecture:** Individual snug **7.0 × 16.0 × 16.0 mm** (`1,293.7 mm³` each) internal 3D-printed rail inserts spaced every **25.0 mm** (`12 / 14 / 16×` for 250 / 300 / 350 mm; **100% infill** annealed **PET-CF / PC-CF / HTPA-CF / PC-PBT-GF**, HDT ≥ `110 °C`, indented side facing linear rail, optional `18 mm` hollow alignment spacers between them) + **M3×28 Grade 5 Ti bolts** (`2.0–2.5 N·m`, `Ø10 × 1 mm` washers + M3 nuts; Grade 2 Ti sheared at `1.76–2.0 N·m`) clamping **rail → front CF wall → solid compressed insert → rear CF wall**, engaging **2 CF walls (`~3.6–4.0 mm` total bearing)** and directing clamping shear into the tube corners ("stress concentrators"). No glue/epoxy is used.
  - **XY-joint end mounting & scale weights:** **31.0 × 16.0 × 16.0 mm** (`5,647.2 mm³` each) printed internal end inserts housing female–female **M5×15 hex standoffs** (`7 mm` or `8 mm` across flats; Beta v7 switches to aluminium hex standoff + centering stop) + M5 nut. Scale-weighed printed insert + standoff kit (`Denald`, 97% annealed PC-CF): **`16 g`** (Al standoff + Ti nut) to **`20 g`** (brass standoff); complete 300 mm Carbonara BOM (`Brazuka` / `Denald`, tube + Ti bolts + inserts + standoffs): **`121 g`**.
- **Controlled Before/After Klipper ADXL345 Benchmark (`HVFDesigns`, Siboor printer, `9/6/26 → 9/8/26`, 2020 + milled joints → Carbonara):**
  - **Y-Axis:** $\omega_0 = 61.2 \to \mathbf{65.8\text{ Hz}}$ (`+7.5%`), $\zeta = 0.044 \to \mathbf{0.063}$ (`+43%` damping), MZV `62.2 → 65.0 Hz` (`11,300 → 12,360 mm/s²`), ZV `63.4 → 68.6 Hz` (`15,480 → 18,180 mm/s²`).
  - **X-Axis:** $\omega_0 = 84.2 \to \mathbf{88.8\text{ Hz}}$ (`+5.5%`), $\zeta = 0.034 \to \mathbf{0.041}$ (`+21%` damping), MZV `85.8 → 89.4 Hz` (`21,480 → 23,330 mm/s²`), ZV `87.6 → 91.4 Hz` (`29,520 → 32,160 mm/s²`).

## 7. Official Website & Monolith Builder Benchmarks (`monolith3d.xyz` & `build.monolith3d.xyz`)
Source: 195 public development updates (`Mar 2025 – Nov 2026`, `CloakedWayne`, `Adeo`, `Zruncho`, `dderg`, `Brazuka`, `FrankRamm`) and live Monolith Builder BOMs:

- **Scale-Measured 10 mm Belt Pairs (`2 × 1658 mm = 3.316 m` at `~20 lbf` / `89 N`):**
  - `Gates GT2 EPDM 10 mm`: `41.0 g` (`12.36 g/m`), `283 Hz` pluck → **`113.8 Hz` ZV**
  - `Gates GT3 2MGT 10 mm`: `49.7 g` (`14.99 g/m`), `257 Hz` pluck → **`110.6 Hz` ZV** (softer base elastomer increases elongation needed & rolling drag)
  - `2GT 10 mm TPU + Kevlar`: `42.7 g` (`12.88 g/m`), `277 Hz` pluck → **`120.4 Hz` ZV** (loses tension at `60–70 °C`)
  - `2GT 10 mm Rubber + Aramid`: `46.4 g` (`13.99 g/m`), `266 Hz` pluck → **`119.4 Hz` ZV**
- **Thermal Press-Fit & Stepper Gasket Tests:**
  - `F695` steel bearing (`Ø13 mm` OD) in 6061 Al housing (`P6` fit, `26 µm` max interference) drops to zero interference above **`~66 °C`** (bearing reaches `~100 °C` in `80 °C` chamber); `M5` Belleville disc springs (`10×5.2×0.25 mm`) restore axial preload across thermal cycles.
  - `2 mm` PTFE stepper thermal isolation gasket (`25 W` / `115 °C` stepper in `80 °C` chamber) reduces mount surface temp from **`109.1 °C max / 104.1 °C avg` → `95.7 °C max / 90.0 °C avg`** (`-13.4 °C` peak / `-14.1 °C` avg).
- **CPAP Blowers, Monolith Toolhead & Chamber Heaters:**
  - Ducted CPAP flow: `WS7040-24-V200` (`5.8 dm³/s`, `+5.5 °C` exhaust heating @ 100% PWM), `WM9290-24V` (`9.2 dm³/s`, throttles to `1.0 dm³/s` @ 25%, quietest), `WM7575-220VAC` (`11.6 dm³/s`, loud HF); `15 mm` HT hose vs `18 mm` ID (`~20%` worst-case drop, lower mass/stiffness).
  - Monolith Toolhead (`37:1` double-start worm extruder, `rotation_distance: 55`, belt-coplanar CoG centered on `MGN12H` raceways) + `50 mm`+V6 HF hotend (`80 W` + `PT1000`): **`83 mm³/s`** LDO ABS (`300 °C` nozzle, `85 °C` chamber, `0.5 A`, `~90%` PWM).
  - Active SLM PTC Chamber Heater kits: `100 W 24V` (`98×32 mm` PTC + `2× 3628` fans) and `500 W AC` (`140×50 mm` PTC + `2× 5032` fans) paired with `10/20 mm` PIR insulation.
- **Monolith Zero (`M0`) & Fixed vs. Flying Parity:**
  - `M0` (`1515` `1.1 mm` wall frame, `6 mm` belts @ `10 lbf`, `500–600 g` moving mass): unsupported bare `MGN12` X-rail hits **`54k–63k` MZV** (`59k–62k` w/ `5 mm` backer; 2WD `30–40k` MZV Y).
  - Matched `750 g` 300 mm comparison: **Fixed gantry (`2040` Y)** vs. **Flying gantry (`2020` Y + `2 mm` SS backers + double SLM Z-joints)** achieved identical IS frequencies within run-to-run variance (`~37–41k` MZV baseline).
  - `Cra-Z` (`2+2+2` double-wishbone `GE5C` gravity-preloaded) kinematic Z suspension drop-in for 3-screw Trident & 4-belt fixed V2.

## 8. BFE (Big Fucking Extruder) — Dual-NEMA17 Dual-LGX/HGX Bowden Extruder
Source: `#user-projects` thread **`BFE (Big Fucking Extruder)`** (`1567989441379700766`, 139 messages, `2026-11-05` to `2026-11-25`, OP `Microwave` / `micreathonn`; pinned GitHub repo [`github.com/micreathonn/BFE`](https://github.com/micreathonn/BFE), PrintDB ID `components/extruders/microwaved-bfe`):

- **Architecture & CAD Geometry (`CAD/BFEV1.STEP`, 66 solids):**
  - **Envelope:** `114.9 × 102.5 × 80.9 mm`; two 48 mm NEMA17 motors mounted side-by-side at `43.0 mm` center-to-center (`X = ±21.5 mm`).
  - **Geartrain:** 2× **17T stainless steel motor hobs** (Mod 0.5, `Ø9.9 mm` OD; stainless required when pairing with metal LGX gears; AliExpress `1005006755339441`) directly driving 2× synchronized pairs of **37T LGX (preferred) or HGX large drive gears** (`Ø19.5 mm` OD, `13.50 mm` pinion-to-gear C-C, `18.60 mm` meshed pair C-C) → exact gear ratio **`37:17` (`2.1765:1`)** (`~25.3 mm/motor-rev` at `~17.5 mm` effective LGX wheel diameter, keeping high-acceleration Bowden PA velocity spikes well inside the flat torque band of NEMA17 steppers).
  - **Equal-Tension Double-Shear Mechanics:** Two main printed housing pieces (**Motor Plate** `30.1 cm³` + **Main Body** `26.3 cm³`) plus 2× **Idler Arms** (`2.28 / 2.30 cm³`) and printed thumbscrew knob (`2.26 cm³`, `63.2 cm³` total printed volume). Static LGX gears and idler arms assemble onto the Motor Plate first to set backlash, then the Main Body caps and double-shears all pins (`2× M3×24 mm`, `4× M3×16 mm`). One shared **`M3×50 mm` SHCS + `3 mm` ID `8–12 mm` spring** tensions both idlers equally for synchronous dual-stage drive. Note: thinner budget AliExpress HGX/LGX gears (`3256808239002515`) require axial shims; do not mix LGX and HGX gear pairs.
  - **Bowden Interface & Cooling:** `2× PC4-M10` couplers + `1× 23 mm` internal `1.9 mm` ID Capricorn PTFE guide; optional extruder-side screw-tensioned Bowden sheath (toolhead side uses rigid mount, retaining string loops for Colphaer sheath). Mounted outside the heated chamber with motor heatsinks + `6015` fan (gears stay cool).
  - **CAD-Derived Mass Estimate:** `~175 g` excl. motors (`~50–66 g` ABS/ASA printed parts + `~74 g` 4× steel LGX gears + `~8.4 g` 2× stainless hobs + `~37.5 g` hardware/couplers) → **`~895 g`** with 2× Moons `MS17HD6P420I-04` (`360 g` each) and **`~950–1000 g`** with heatsinks + 6015 fan (consistent with `Microwave`'s *"weigh 1 kg"* note; **0 g** added to moving gantry/toolhead mass since frame-mounted).
  - **BOM Cost:** `~$50` (budget HGX gears + generic NEMA17s) to `~$140` (steel LGX gears + Moons NEMA17s); reputable motors recommended (`Moons / Wantai / OMC / LDO`).
- **Empirical Volumetric Flow, Grip & High-Accel Bowden Benchmarks (`Microwave`, 350 mm Voron Trident + MBT Tricorn):**
  - **Max Flow / Grip Limit (`ABS @ 300 °C`, `2.0 A` per NEMA17):** Starts skipping/grinding only at **`100 mm³/s`** (vs `~65 mm³/s` on DiodeKing's extruder and `50–60 mm³/s` on Boombox). Failure mode is **filament grinding** (dual-LGX grip `~130 N` est.), not motor stall (dual NEMA17 torque headroom `~150–200 N`).
  - **High-Speed Bowden Print Tests (`350 mm` Trident, ABS & PET-GF):**
    - Test cube 1 (ABS): `500 mm/s`, `25,000 mm/s²`, `PA = 0.08 s`, `smooth_time = 0.02 s` — crisp corners.
    - Test cube 2 (ABS): `500 mm/s`, `40,000 mm/s²` — extruder keeps up cleanly.
    - Dial-in runs (ABS): `500 mm/s`, **`50,000 mm/s²`**, **`20 SCV`** (`25k` top layers), `PA = 0.09 s` / `0.02 s` smooth time → refined to `PA = 0.085 s`, `smooth_time = 0.01 s` (also tested `PA ≈ 0.12 s @ 25k` and half bridging PA in OrcaSlicer; rebuild with tighter backlash eliminated sawtooth PA artifact).
    - Functional parts (PET-GF PSU enclosures): `500 mm/s`, `30,000 mm/s²` everything.
  - **Mounting & Routing Guidance:** Mount **top center** on panel/frame (5 mm steel panel alone easily supports BFE without extra extrusions), angled backwards or forwards to ease PTFE bend radius. Stock Trident `~80 mm` headroom above gantry works, though **`+50 mm` extra top clearance (`~130 mm` total)** is ideal for Bowden bend radius. Keep Bowden tube as short as possible (critical for PA); CPAP hose length is less sensitive and can be routed cleanly alongside.

## 9. CW's Fixed Gantry Conversion (`MONOLITH 300`) & Simpla Isolation Feet
Source: `#members-projects` thread **`CW's Fixed Gantry Conversion`** (`1564391176369606726`, 184 messages, `2026-10-26` to `2026-11-24`, OP `CloakedWayne`, plus `zruncho` M0 foot tests; preset [`examples/cw_fixed_gantry_300.yaml`](../examples/cw_fixed_gantry_300.yaml), PrintDB `assemblies/printers/monolith-cw-fixed-gantry-300`):

- **Machine Architecture (`MONOLITH 300` — *Road to 50k* Testbed):**
  - Converted from a **Voron V2.4 300 LDO kit** (`300×300 mm` bed / `305 mm` PEI sheet retained; Mainsail `X=150`, `Y=298`) to a **fixed-gantry AWD CoreXY** at *"standard Trident height −20 mm insulation"* with the entire electronics bay (**BTT Octopus Pro** + **Raspberry Pi**) relocated **above the gantry** behind a perforated top front cover and filament spools stored inside the heated chamber.
  - **Thermal Performance (Mainsail log, `2026-11-10`):** **`19.5 °C → 80.0 °C` chamber in 9 minutes** with **20 mm foil-faced PIR insulation** and active PTC chamber heating (`Heater Fins` thermistor; snapshot at 9 min: Bed `99.4/100.0 °C @ 36%`, Chamber `80.0/80.0 °C @ 78%`, Extruder `150.0 °C @ 10%`, Beacon Coil `70.9 °C`).
  - **Gantry, Toolhead & Motion:** **Carbonara 20×20 CF X-beam** + front-mounted rail, **inner-mounted Y-rails**, metallic **CNC/SLM XY-joints**, metallic **SLM/CNC CPAP toolhead** + **Beacon** eddy probe + **WS9290 CPAP** blower (`40–50%` PWM + Mellow pot intake filter, front-extrusion umbilical chain), printing functional parts at **`50,000 mm/s²` accel / `50 mm/s` SCV**.
  - **Experimental `Cra-Z` Suspension:** Vertical Z-rails + vertical leadscrews with top-mounted Z steppers driving curved **GE5C double-wishbone arms** to the bed; CW notes the current linkage still exhibits an **~5× stiffness ratio** between stiffest and weakest directions and high sensitivity to rod length.
- **Simpla Isolation Feet (`Isolation foot.step`, 481 KB, pinned):**
  - Replaces Voron BOM rubber feet with **2 printed parts/corner** + **`F8-22M` (`8×22×7 mm`) thrust bearing** flipped for lateral seismic isolation + **`3070` natural latex tubing (`3 mm ID × 7 mm OD`, `~119 mm`/foot)** + **`45×38×3.5 mm` O-ring** base (`~25%` perceived noise reduction by CW ear test).
  - **`zruncho` Monolith Zero (`M0`) ADXL Benchmarks (high-CG narrow printer comparison):**
    - `2026-05-25` M0 2WD (`OMC 2504 @ 3.3 A`, baseline before feet): **X `MZV 142.2 Hz` (`≤59.6k`)** / `ZV 144.6 Hz` (`81.5k`); **Y `ZV 101.0 Hz` (`≤39.8k`)** / `MZV 104.0 Hz` (`31.9k`).
    - `2025-10-04` M0 AWD (`4× 2504 @ 2.5 A`, old gantry): **X `MZV 185.2 Hz` (`≤101.0k`)**; **Y `MZV 132.0 Hz` (`≤51.3k`)**.
    - `2026-11-23` M0 2WD (`FOC + Simpla feet`): tall/top-heavy M0 exhibited coupled frame-rocking split mode on Y (`~86 Hz` + `~235 Hz`, `MZV 62.6 Hz ≤11.5k` / `3HUMP_EI 174.6 Hz ≤22.3k`) while X shifted up (`ZV 243.4 Hz` / `MZV 253.0 Hz ≤188.6k`), confirming that low-lateral-stiffness isolation feet can couple with tall, top-heavy printers (`Sayomi` saw zero IS shift on a wider Trident).

## 10. Silverback (`V2.7611`) 300 Doomolith AWD & Fabreeko/ULS Lightweight MGN12H Controlled A/B Swap
Source: `#monolith-builds` thread **`Silverback (V2.7611) 300 - Doomolith AWD 9mm Build`** (`1444167462643044372`, 2,212 messages, `2025-11-29` to `2026-11-23`, OP `komikaze`; capture `data/touchstones/discord_captures/20261206_silverback_doomolith_awd_and_uls_rail_ab.json`, preset [`examples/silverback_v24_300_doomolith_awd.yaml`](../examples/silverback_v24_300_doomolith_awd.yaml), PrintDB `assemblies/printers/silverback-v24-300-doomolith-awd`):

- **Scale-Weighed 350 mm MGN12H X-Rails (`2026-03-20` & `2026-03-31`, msgs `1484385429724725388` & `1488377514685628466`):**
  - **Fabreeko HoneyBadger Berserker MGN12H 350 mm (`BSRK-LR12H-350`)** — solid steel rail + H carriage: **`274 g`** (confirmed on two independent digital scale photos; PrintDB `components/linear_rails/fabreeko-berserker-mgn12h`).
  - **Fabreeko / ULS Lightweight Drilled MGN12H 350 mm (`ULS FBCS12NH BBABEKBG`, Z1 preload, yellow end caps)** — two circular through-holes drilled per 25 mm mounting bay: **`206 g`** (**`-68 g` / `-24.8%`** vs Berserker 350 mm; PrintDB `components/linear_rails/fabreeko-uls-lightweight-mgn12h`).
- **Controlled Same-Day A/B X-Rail Swap (`komikaze`, Voron Trident 300 2WD, `2026-03-31`, Shake&Tune v6.0.0 SWEEPING ApH 60.0, matched belt tension, msgs `1488377514685628466`–`1488378788638232666`):**
  - **Machine:** Stock printed Voron Trident 300 2WD, 2020 Al X-beam, 6 mm belts, PC panels, A4T + OG Rapido + KutteR + Miró Extruder + Vitalii CNC SB/Xol carriage + Beacon Rev D (no ADXL) + NH36 onboard ADXL.
  - **X-Axis (invariant as expected — X-rail is stationary during X moves):** MZV `59.2 → 58.6 Hz` (`0.990×`, `10,350 → 10,170 mm/s²`); ZV `63.4 → 62.8 Hz` (`0.991×`).
  - **Y-Axis (−68 g moving mass reduction alone):** MZV **`37.8 → 39.2 Hz`** (**`1.037×`**, `4,180 → 4,490 mm/s²`, **`+7.4%` accel**); ZV `39.4 → 41.0 Hz` (`1.041×`); $\omega_0$ `37.1 → 38.8 Hz` (`1.046×`). PrintSim predicts **`1.032×`** on Y (`-0.5%` ratio error) and `1.000×` on X.
- **Silverback Pre-Conversion Baseline (`2025-11-28`, msg `1444171076383932507`, Shake&Tune v5.1.1 SWEEPING ApH 60.0):**
  - Voron 2.4 300 2WD with CNC A/B mounts & XY joints, ChaoticLabs hollow CF tube X-beam, 6 mm Gates belts, A4T + WWG2 + Dragon Ace + Beacon Rev H + Nitehawk-36 (owner caveats out-of-square 2020 frame & CF-tube Y artifacts): **X `MZV 61.0 Hz`** (`10,890 mm/s²`, $\omega_0$ `61.6 Hz`, $\zeta$ `0.066`), **Y `ZV 43.8 Hz`** (`7,410 mm/s²`, $\omega_0$ `43.8 Hz`, $\zeta$ `0.065` + ~99 Hz secondary peak forcing `2HUMP_EI 65.8 Hz` / `4,730 mm/s²`).
- **Silverback Doomolith AWD 9 mm Target Build (WIP — gantry installed `2026-11-11`, shaper graphs pending):**
  - **Fabreeko Badger Box 4040 DoomCube** frame + **0.188" (4.76 mm) Xometry powder-coated 5052 Al structural side panels** + melamine foam insulation, **Monolith CNC AWD 9 mm** gantry + CNC Z joints, **4× OMC `17HS19-2504S-H-V1` (S55)** @ 48 V external TMC5160 Plus, **Carbonara** CF X-beam + **ULS Lightweight MGN12H 350 mm** X-rail (`206 g`), **9 mm** closed-loop Gates EPDM belts, dual-carriage BST MGN9 Z rails, top-mounted electronics + upper Z drives. PrintSim projects **effective X `146.8 Hz` / Y `99.0 Hz`** (**MZV `152.5 Hz` / `103.2 Hz`**, `31,400 mm/s²`).

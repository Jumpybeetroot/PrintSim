# PrintSim Physical Measurement Campaign Protocol

Field-ready protocol for one unified physical measurement campaign serving Research Priorities **Ranks 3, 5, 7, 9, 15, and 21** (see [RESEARCH_PRIORITIES_2026-12-04.md](RESEARCH_PRIORITIES_2026-12-04.md) and [GOLD_STANDARD_MACHINES.md](GOLD_STANDARD_MACHINES.md)).

## 1. Campaign Scope & Rank Mapping

| Rank | Objective | Primary Data Artifact | Acceptance Gate |
|---:|---|---|---|
| **3** | Blind, machine-grouped benchmark + gold core | `machine_id`, weighed hardware, raw ADXL CSVs, full firmware shaper output | ≥1 held-out physical printer scored once against frozen predictions; gold checklist passes `--gold-audit` |
| **5** | Ringing decay & damping calibration | 3× repeat sweeps + multi-amplitude ring-down time series | Held-out damping ratio (absolute error + MAPE) & post-corner decay beat baseline |
| **7** | Closed-loop virtual-to-physical print validation | Frozen G-code coupon (`scripts/gen_validation_coupon.py`) + measured print sheet | Reproducible specimen; PrintSim ranks two settings on a held-out part with uncertainty disclosed |
| **9** | Non-CoreXY architecture coverage | Bedslinger (2 bed loads) + Delta (center & edge) + CoreXY sweeps | Family-specific bias & tails published with independent machine counts |
| **15** | Nozzle-vs-bed relative motion (complex FRF) | Synchronized dual-ADXL time series (nozzle + bed) & sensor relocation pair | Complex subtraction predicts held-out transfer & printed ringing wavelength |
| **21** | Causal single-factor A/B hardware swaps | Blocked single-factor swaps + baseline reassembly (`A -> B -> A'`) | Separates within-build noise ($\sigma_{\text{repeat}}$), rebuild noise ($\sigma_{\text{rebuild}}$), and factor delta |

---

## 2. Machine-Grouped Blind Benchmark Rules (Rank 3)

1. **Physical Machine Identity (`machine_id`):** Assign one immutable `machine_id` (e.g., `trident300_lab01`, `bedslinger_lab02`) to each physical printer. Every sensor swap, temperature soak, mass perturbation, and hardware upgrade on that printer shares the same `machine_id`.
2. **Blind Holdout Protocol:**
   - Before tuning any PrintSim model coefficients, designate at least one complete physical printer (`machine_id`) as the **blind holdout**.
   - Freeze PrintSim predictions for the holdout (record git commit SHA, printer spec YAML, and full JSON output) *before* opening or inspecting the holdout's measured CSVs or coupon measurements.
   - Score the unopened holdout measurements **once** and publish independent-machine count, held-out absolute error, paired-change error, and uncertainty.
3. **Gold Hardware-Evidence Checklist** (required for every campaign printer; verified via `uv run printsim shaper-benchmark --gold-audit`):
   - **Weighed masses** (calibrated scale, ±1 g): `toolhead.total_mass_g` (list every attached part: hotend, extruder, probe, toolboard, fans, umbilical/chain), moving bed assembly mass (bedslingers), and separable gantry/effector mass.
   - **Firmware metadata**: `klipper` or `kalico`, exact git version/commit, run date (`YYYY-MM-DD`), `pick_rule`, `max_shaper_freq_hz`, `max_smoothing_mm`, and `test_max_freq_hz`.
   - **Sensor mount geometry**: exact mounting point (toolboard, nozzle block, bed plate), rigid vs. printed bracket, axis alignment, and `(dx, dy, dz)` offset in mm from nozzle tip.
   - **Belts**: brand, width (mm), and tension measurement (gauge reading in lbf/N, or pluck frequency in Hz with exact free-span length in mm).
   - **XY drives**: motor model, run current (A), bus voltage (V), and drive mode (`2wd` vs. `awd`).
   - **Raw firmware output**: save raw `calibration_data_*.csv` / `resonances_*.csv` locally in `data/touchstones/adxl_csvs/` and full `SHAPER_CALIBRATE` console text (`x_fits`, `y_fits`, `x_recommended`, `y_recommended`).
   - **PrintDB persistence**: commit verified hardware measurements to `PrintDB/data/` with explicit unit suffixes, verification tier, and source notes.

---

## 3. Core ADXL Sweep & Mass-Perturbation Protocol (Ranks 3, 5, 21)

Run this sequence for each tested machine and condition:

1. **3× Repeat Sweeps per Condition:** Execute three back-to-back `TEST_RESONANCES` / `SHAPER_CALIBRATE` sweeps on X and Y without touching hardware, belts, or mounts. This establishes within-build repeatability ($\sigma_{\text{repeat}}$). Record `ACCEL_PER_HZ`, `MIN_FREQ`, and `MAX_FREQ`.
2. **Two Workspace Positions:**
   - **Center:** `(0.50 * X_max, 0.50 * Y_max)` at `Z = 20 mm`.
   - **Off-Center Edge:** `(0.85 * X_max, 0.85 * Y_max)` (or documented near-corner safe coordinate) at `Z = 20 mm`.
3. **Known Mass-Delta Perturbation (`+50 g`):**
   - Rigidly bolt a weighed test mass (nominally **+50.0 g**, e.g. M3/M5 steel washer stack or brass block, weighed to ±0.1 g) to the toolhead as close to the nozzle/hotend center of mass as practical.
   - Run **3× repeat sweeps** at center (and edge if time permits).
   - Remove the test mass and run **1× verification sweep** to confirm return to baseline.
   - *Purpose:* Separating measurement noise, sensor-mount compliance, and true inertial frequency shifts ($\Delta f / f \approx -\frac{1}{2}\Delta m / m_{\text{eff}}$).

---

## 4. Ring-Down / Log-Decrement Decay Capture (Rank 5)

Swept-sine PSD half-power bandwidth can conflate overlapping modes and sweep-rate broadening. Supplement sweeps with free-decay ring-downs:

1. **Excitation:** Command a short, sharp axial move to a dead stop (e.g., 20 mm move along X or Y with input shaper **disabled**) while logging raw accelerometer samples at full rate (3200 Hz).
2. **Multi-Amplitude Check:** Capture 3× repeats at **two excitation levels** (e.g., `3,000 mm/s²` and `8,000 mm/s²`) to expose amplitude-dependent joint friction/damping.
3. **Estimator Rules:**
   - **Isolated single mode:** Use **log decrement** over $n$ clean cycles:
     $$\delta = \frac{1}{n}\ln\left(\frac{x_0}{x_n}\right), \qquad \zeta = \frac{\delta}{\sqrt{4\pi^2 + \delta^2}}$$
   - **Overlapping modes:** Use a **multi-mode damped-sinusoid fit** to the time series.
   - Always record the estimator (`log_decrement`, `multi_mode_fit`, `half_power`, or `shaketune`) alongside `x_damping_ratio` / `y_damping_ratio`, and preserve the raw time-series CSV.

---

## 5. Synchronized Nozzle-vs-Bed Complex FRF Capture (Rank 15)

Separate magnitude-only PSDs cannot recover relative nozzle-to-bed motion because phase is lost.

1. **Hardware Setup:** Mount two identical accelerometers on a **shared timebase** (same Klipper host/MCU clock):
   - **Sensor A (Nozzle):** Rigidly mounted on the cold nozzle/heater block (or nozzle-tip fixture).
   - **Sensor B (Bed):** Rigidly mounted on the build plate directly beneath the test XY coordinate.
2. **Synchronized Acquisition:** Run 3× repeat sweeps at **bed center** and **off-center edge** while recording both sensors simultaneously.
3. **Relative Motion Calculation:** Subtract synchronized time histories directly ($a_{\text{rel}}(t) = a_{\text{nozzle}}(t) - a_{\text{bed}}(t)$) or subtract complex frequency response functions $H_{\text{rel}}(\omega) = H_{\text{nozzle}}(\omega) - H_{\text{bed}}(\omega)$ referenced to the common excitation. Never subtract magnitude-only spectra.
4. **Sensor-Relocation Pair:** On the same machine, also record a paired sweep comparing the permanent **toolboard** accelerometer against the **nozzle-block** accelerometer to validate toolhead receptance coupling (`rcsa.py`).

---

## 6. Single-Factor A/B Swaps & Multi-Architecture Plans (Ranks 9, 21)

### Single-Factor A/B Swap Blocking (Rank 21)
- **Block by `machine_id` and calendar day** (constant ambient temperature and operator).
- **One factor per swap:** Change only one physical variable at a time (e.g., belt width *or* tension *or* toolhead mass — never an unseparated multi-part kit unless also testing individual factors).
- **Baseline Reassembly Check (`A -> B -> A'`):** Always restore baseline hardware after measuring `B` and run 3× repeat sweeps (`A'`). Compare:
  - Within-build repeatability: $\sigma_{\text{repeat}}$ (across 3 repeats within `A`)
  - Rebuild variability: $\sigma_{\text{rebuild}} = |A' - A|$
  - True factor effect: $\Delta_{B-A} = B - \frac{1}{2}(A + A')$
- **Interactions:** When two factors may interact (e.g., belt width × tension), run all four combinations ($2 \times 2$ block). Report package deltas and isolated component deltas separately.

### Multi-Architecture Plans (Rank 9)
- **CoreXY:** Run Section 3 (center + edge + `+50 g` toolhead mass). Document 2WD vs. AWD, belt width, and gantry beam/rail spec.
- **Bedslinger:** Weigh the complete moving Y-bed assembly (carriage, plate, magnet, build sheet). Run 3× sweeps on X and Y at **two bed loads**:
  1. Empty bed (`+0 g`)
  2. Loaded bed (`+250 g` or `+500 g` rigid mass clamped at bed center)
- **Delta:** Document effector mass, arm length, rod mass, and tower radius. Run 3× sweeps at **two XY positions** at a fixed, documented Z height:
  1. Bed center `(0, 0)`
  2. Off-center edge (`r = 0.75 * R_bed`, both toward a tower and between two towers)
- **Feet / Bench Isolation A/B Swap (Currently Unmeasured Gap):** No controlled same-machine ADXL frequency + damping-ratio sweep across feet (`rigid_bolted` vs `rubber_feet` vs `hula_feet` / `sorbothane_50d` vs `paver_on_foam` vs `suspended_lines`) exists yet in public datasets or the Monolith/Voron Discord archive (current evidence consists of CNC Kitchen's Prusa MK2 SPL-only noise series and qualitative zero-IS-shift reports on heavy CoreXY Tridents). To calibrate coupled mount-mode damping directly:
  1. Keep machine hardware, belt tension, bed position, and supporting bench surface identical; record bench construction and total printer mass.
  2. Run 3× X and 3× Y raw `TEST_RESONANCES` CSV sweeps (down to `5 Hz`) in `A -> B -> A'` order: e.g. `rubber_feet` → `hula_feet` / `sorbothane_50d` → `paver_on_foam` → `rigid_bolted` (clamped to bench) → `rubber_feet`.
  3. Prefer both a light bedslinger (`f_drive ~ 40–50 Hz`, where coupled mount damping `Δζ` is largest) and a stiff CoreXY (`f_drive ~ 80–120 Hz`, where mount modes should stay decoupled while ADXL mount peaks remain visible below 25 Hz).

---

## 7. Frozen Validation Coupon Run Sheet (Rank 7)

Use the deterministic generator to produce the exact G-code shared between physical prints and PrintSim virtual prints:

```bash
uv run python scripts/gen_validation_coupon.py --out coupon_v1.gcode
uv run printsim evaluate examples/<printer>.yaml --gcode coupon_v1.gcode --json --no-segments
```

The coupon fits inside a `70 × 60 mm` footprint (default origin `(40, 40)` mm) and contains three features:
1. **First-layer patch** (`20 × 20 mm`, Layer 0): Cold-to-hot Z-gap, squish, and warp check.
2. **Sharp 90° corner + straight ringing wall** (`30 mm` Y lead-in → `90°` corner → `45 mm` X wall, 15 layers): Post-corner ringing wavelength and decay amplitude.
3. **Speed-step transition wall** (`15 mm` slow → `15 mm` fast → `15 mm` slow, 15 layers): Pressure-advance (PA), volumetric flow, and local bead-width check.

### Physical Run Log (record per printed coupon)
- `machine_id`, date, operator, ambient temp (°C)
- Coupon `BODY_SHA256` (from G-code header) and firmware setting pair being compared (e.g., `PA=0` vs. `PA=0.04`, or `shaper=off` vs. `shaper=mzv`)
- Filament material, brand, color, and spool/lot ID; nozzle & bed temperatures (°C)
- **Elapsed motion time** (s, excluding heat-up/homing)
- **Weighed part mass** (g, ±0.01 g)
- **Ringing wall:** measured wavelength (mm) and peak-to-valley amplitude (µm) at 5 mm, 15 mm, and 30 mm past the 90° corner (state instrument & resolution)
- **Speed-step wall:** measured wall thickness/bead width (mm) in slow-1, fast, and slow-2 zones, plus corner bulge width (mm)
- **First-layer patch:** thickness (µm) at center and 4 corners + visual/tactile adhesion & warp note
- **Repeatability:** print ≥2 coupons per setting and report mean ± half-range.

---

## 8. Data Packaging & Verification Commands

Store local raw CSVs under `data/touchstones/adxl_csvs/<machine_id>/` using:
`<YYYY-MM-DD>_<condition>_<pos>_<axis>_run<1..3>.csv`

```bash
# Parse firmware console output or CSV into benchmark YAML
uv run printsim parse-shaper-output pasted.txt

# Audit gold checklist compliance
uv run printsim shaper-benchmark --gold-audit

# Run regression gate
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3
```

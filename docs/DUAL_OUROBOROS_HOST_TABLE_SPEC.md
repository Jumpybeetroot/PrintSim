# Dual-Ouroboros + Kalico `host_table` Coupled FOC Simulation & Firmware Blueprint

**Date:** 2026-12-02  
**Status:** Theoretical & Simulation Study — **all results in this document are simulated, not hardware-verified**  
**Companion Roadmap:** [DUAL_OUROBOROS_BELT_COUNTER_ROADMAP.md](DUAL_OUROBOROS_BELT_COUNTER_ROADMAP.md)  
**Reference Printer Spec:** [dual_ouroboros_reference_spec.yaml](dual_ouroboros_reference_spec.yaml)

---

## Executive Summary

Prior to PrintSim's time-domain SIL/FIL virtual bench (`src/printsim/sil/`), `evaluate_printer()` modeled `foc_ff_source: host_table` solely as a capability flag (`drive_follows_command = True` vs. Kalico's `0.8×` penalty for internal MCU feedforward). To understand what a real **Dual-Ouroboros (4× TMC4671 48 V FOC)** `host_table` stack actually looks like in time-domain motion, current, voltage, belt tension, and closed-loop tracking — before cutting metal or writing MCU firmware — we ran a 13-experiment coupled **25 kHz two-mass belt + TMC4671 closed-loop FOC** simulation on the **2026-12-02 (`2020` / `9 mm @ 65 N`)** reference Trident 300 AWD snapshot (prior to the 2026-12-03 `extrusion_3030` + `gt2_10mm @ 80 N` update to `docs/dual_ouroboros_reference_spec.yaml`).

Seven headline engineering findings emerged:

1. **Kelvin-Voigt Belt Damping vs. Kalico's Ground-Damped Kernel (`+92 µm` shift / `51 µm` 2D skew):** Kalico's polynomial `smooth_flatness` kernel assumes viscous damping to ground, leaving an uncancelled `+2ζ/ω_n` time advance (`+92.4 µm` at `500 mm/s`) on a real internally damped belt. When X and Y damping diverge, 45° corners shear by `51.1 µm` vs. `11.1 µm` with an exact 1-pole causal Kelvin-Voigt stretch filter.
2. **Linear Interpolation on the MCU Is Mandatory; Tick Rate Beyond 1–2 kHz Is Not:** `1 kHz` staircase zero-order hold (ZOH) explodes motor tracking error to `226 µm` and hammers the PID with `1.29 A` of junk current; **piecewise-linear interpolation** at `1 kHz` (`47 KB/s` total for 4 motors) or **Adaptive PWL** (`42.5–61.2 KB/s` peak, `~2.4 KB` STM32H723 ring buffer) achieves `0.5–1.0 µm` chord accuracy.
3. **48 V Electrical & Belt-Slack Headroom Are Massive:** Even at `100,000 mm/s²` and `1,000 mm/s` with `0.60 T` flatness pre-kicks, per-motor current peaks at `1.60 A` (`45%` of Ouroboros `ENCSTP`'s `3.54 A peak`) and bus demand peaks at `25.3 V` (`57%` of `44.2 V` usable). On 4× AWD with a `717 g` Y gantry, `9 mm @ 65 N` belts still hold `27 N` of minimum tension at `140,000 mm/s²` on the worst bed edge.
4. **Span-Weighted AWD `tau_FF(x, y)` Is a Free 8× Win at Bed Edges:** At `Y = 25 mm`, Monolith AWD front/rear belt spans split ~75/25. Splitting torque feedforward by span stiffness cuts edge PID fighting **8×** (`193 → 23 mA`) and ringing **3.6×** (`7.50 → 2.08 µm` at `80k`). Adding **Active Differential Pre-Stretch** (`x_m,r ≠ x_m,f`) equalizes dynamic span tension 50/50 and raises `T_min` by `+12–18 N` up to `170k` motor saturation.
5. **Impedance-Matched TMC4671 Velocity Loop = Zero-Mass Electronic Belt Damper:** Because `host_table` supplies 99% of motion torque via `0x65`/`0x67`, you do **not** want an over-stiff `500–1,200 Hz` PID loop (which reflects belt waves like a concrete wall). Tuning TMC4671 velocity bandwidth to **`140–220 Hz`** ($B_{\text{servo}} = m_{\text{rot}} \cdot 2\pi f_{\text{BW}} \approx 1.4\text{–}2.2 \times m_y \omega_n$) **triples effective belt damping ($\zeta = 0.065 \to 0.16\text{–}0.20$)** symmetrically across `±8%` detuning — unconditionally passive, zero sensors, zero moving mass.
6. **Two-Mode `host_table` Rescues a `2020` Frame on Ringing, Not Fine Detail:** Cancelling the `73.9 Hz` open-front-portal mode drops ringing 22× (`66.7 → 3.0 µm`), but pays a **4× corner-rounding penalty** (`115 µm` vs. `28.6 µm` on `3030`) and loses ground if the frame mode shifts `-5%` (`19.1 µm` vs. `4.15 µm` on `3030`).
7. **Online $I_q$ Drift Tracking Works (`±0.8–1.5%` Floor); AWD Differential $I_q$ Is a Slam Dunk:** Iterative 3-parameter RLS on `Iq_actual − Iq_FF` pulls `±6%` belt creep back within `~±1%` over 20–60 moves (~2–3 s) while recovering MGN9H rail friction (`2.0 ± 0.1 N`); use a `±1.5%` deadband to avoid chasing quantization jitter. Motor-to-motor differential $I_q$ sees Belt A/B tension mismatch (`18–37 mA`) and front/rear span sharing (`293 mA`, ~40× noise floor) cleanly in DC.

---

## 1. Simulated Machine Baseline (2026-12-02 `2020 / 9 mm @ 65 N` Snapshot of `dual_ouroboros_reference_spec.yaml`)

Extracted directly from `evaluate_printer()` on the 2026-12-02 snapshot of [dual_ouroboros_reference_spec.yaml](dual_ouroboros_reference_spec.yaml) (`extrusion_2020`, `gt2_9mm @ 65 N`; subsequently updated on 2026-12-03 to `extrusion_3030` + `gt2_10mm @ 80 N`) and PrintDB's Ouroboros `ENCSTP` record (`PrintDB/data/components/motors/isik-tech-ouroboros-encstp.yaml`):

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Y belt mode ($f_y$, $T_y$, $\zeta_y$, $m_y$) | `111.21 Hz`, `8.99 ms`, `0.0650`, `716.7 g` | Center-of-bed modal baseline (as-built, no FOC settings) |
| X belt mode ($f_x$, $T_x$, $\zeta_x$, $m_x$) | `172.47 Hz`, `5.80 ms`, `0.1042`, `203.6 g` | 130 g Microwaved Bowden SLM + Carbonara CF X-beam |
| 20T GT2 pulley pitch radius ($r$) | `6.3662 mm` | `40.0 mm/rev` linear travel |
| Motor rotor inertia ($J_r$, per motor) | `82 g·cm²` (`8.2e-6 kg·m²`) | 4× AWD reflected mass $m_r = 4 J_r / r^2 = \mathbf{809.3\text{ g}}$ |
| Motor-to-load inertia ratio ($m_r / m_y$) | **`1.13:1`** | Near-ideal 1:1 match (~53% rotor inertia, ~47% belt load torque) |
| Ouroboros `ENCSTP` electrical | `R = 1.20 Ω`, `L = 1.60 mH` *(datasheet; Dec 2 sweep used pre-datasheet `0.78 Ω / 1.15 mH`)*, `2.5 A RMS` (`3.54 A peak`) | $K_{t,\text{rms}} = 0.220\text{ N}\cdot\text{m/A}_{\text{rms}}$, $K_{t,\text{peak}} = 0.1556\text{ N}\cdot\text{m/A}_{\text{peak}}$ |
| Supply bus ($V_{\text{bus}}$) | `48.0 V DC` (`44.2 V` usable @ 92% duty) | Dual H-bridge 2-phase stepper drive (Ouroboros TMC4671) |
| Belt characteristic impedance ($Z_{0,y} = m_y \omega_y$) | **`501 N·s/m`** | Governs impedance-matched FOC damping (§8) |

---

## 2. Concrete 1 kHz `host_table` Waveform Anatomy

Each row streamed per motor channel carries `[t_us, pos_motor, vel_ff (TMC4671 0x67), torque_ff / Iq_ff (TMC4671 0x65)]`, where two-mass torque feedforward splits rotor acceleration and belt/load acceleration:

$$\tau_{\text{FF},i}(t) = J_r \frac{a_{\text{motor}}(t)}{r} + w_i(x, y)\, r \, \big(m_{\text{axis}}\, a_{\text{load}}(t) + F_{\text{fric}}(\dot{x}_{\text{load}})\big)$$

with $w_i = \frac{1}{4}$ at bed center (4× AWD) and span-weighted $w_i(x, y)$ away from center (§6).

### Sample 1 kHz Rows — `50,000 mm/s²` Y Ramp (`0 → 500 mm/s`, `window = 0.60 T` = `5.33 ms`)

| `t` (ms) | `x_load` (mm) | Belt lead `x_mot − x_load` (µm) | `v_FF` `0x67` (RPM) | `a_mot` (mm/s²) | `tau_FF` `0x65` (mN·m / motor) | `Iq_FF` (A peak / motor) | Physical Phase |
|---:|---:|---:|---:|---:|---:|---:|---|
| 6 | 0.001 | `+0.9` | 6 | `+13,370` | `+18.2` | `+0.12` | Non-causal pre-kick starts |
| 7 | 0.018 | `+16.5` | 47 | **`+35,495`** | `+58.6` | `+0.38` | Hump 1 — wind belt ahead of load |
| 8 | 0.069 | `+53.6` | 99 | `+29,811` | `+74.3` | `+0.48` | Mid-dip — belt pulling gantry |
| 9 | 0.149 | `+88.2` | 133 | `+20,123` | `+79.5` | `+0.51` | Catching load velocity |
| 10 | 0.251 | `+100.0` | 173 | **`+36,296`** | `+104.3` | `+0.67` | Hump 2 — lock onto 50k plateau |
| 11–15 | 0.37–1.25 | **`+100.5..100.8`** | 244–544 | `+50,000` | **`+121.9`** | **`+0.78`** | Steady 50k accel (`64.4` rotor + `57.5` load mN·m) |
| 16 | 1.50 | `+99.8` | 613 | `+36,630` | `+103.6` | `+0.67` | Unwind starts ahead of cruise |
| 17 | 1.75 | `+84.1` | 647 | **`+14,505`** | `+63.2` | `+0.41` | Early pulley braking |
| 18 | 2.00 | `+47.0` | 670 | `+20,189` | `+47.5` | `+0.31` | Release stored belt stretch |
| 19 | 2.25 | `+12.3` | 710 | **`+29,877`** | `+42.3` | `+0.27` | Catch gantry cleanly at cruise |
| 20 | 2.50 | `+0.5` | 746 | `+13,704` | `+17.5` | `+0.11` | Settled |
| 21 | 2.75 | **`+0.1`** | **750** | `0` | `+0.1` | `0.00` | Cruise (`0.037 µm` ideal residual ringing) |

**Why internal MCU FF fails (`0.8×` penalty):** During `t = 6–10 ms` and `16–20 ms`, rotor acceleration and gantry acceleration are **out of phase** while the `101 µm` belt stretch winds up and unwinds over `~5 ms`. An MCU differentiating live step pulses is strictly causal and lacks the two-mass load acceleration split, causing `52.2 µm` of ringing and `1.03 A` of PID panic (§4).

---

## 3. Kelvin-Voigt Internal Belt Damping vs. Kalico's Ground-Damped Kernel

Kalico's polynomial `smooth_flatness` kernel inverts a **ground-referenced viscous damper**:

$$G_A(s) = \frac{\omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2} \implies G_A^{-1}(s) = 1 + \frac{2\zeta}{\omega_n} s + \frac{s^2}{\omega_n^2}$$

That assumes $\zeta = 0.065$ comes from `~33 N` of viscous drag to ground at `500 mm/s`. Real MGN9H rail drag is `~1.5–2.5 N` Coulomb + minimal viscous drag; most modal damping comes from **internal belt/pulley/joint hysteresis** (Kelvin-Voigt relative-velocity damping):

$$G_B(s) = \frac{2\zeta\omega_n s + \omega_n^2}{s^2 + 2\zeta\omega_n s + \omega_n^2}$$

Feeding Kalico's ground-damped inverse $G_A^{-1}(s)$ into a real internally damped belt $G_B(s)$ cancels the poles identically, **but leaves an uncancelled pure time advance**:

$$G_B(s)\,G_A^{-1}(s) = 1 + \frac{2\zeta}{\omega_n} s$$

On Y (`111.2 Hz`, $\zeta = 0.065$), $\Delta t = \frac{2\zeta}{\omega_n} = \mathbf{+0.186\text{ ms}}$ = **`+92.4 µm` cruise shift at `500 mm/s`** (`+148 µm` at `800 mm/s`).

| Damping Model & Inverse (`50k Y @ 500 mm/s`, `0.60 T`, ideal continuous servo) | Post-Move Ringing | Synced Tracking Err | Cruise Shift |
| :--- | :---: | :---: | :---: |
| Matched: Real Kelvin-Voigt belt + KV exact inverse | **`0.70 µm`** | **`2.89 µm`** | **`+0.3 µm`** |
| Matched: Ground-damped plant + Kalico `smooth_flatness` | `0.69 µm` | `3.39 µm` | `+0.1 µm` |
| **Mismatch: Real KV belt + Kalico ground-damped `smooth_flatness`** | `1.58 µm` | **`95.49 µm`** | **`+92.4 µm`** |

### Exact Causal Kelvin-Voigt Stretch Filter (Drop-In Fix)

Instead of adding $+\frac{2\zeta}{\omega_n}\dot{x}_L$ to $x_m$, solve for the belt stretch $u(t) = x_m(t) - x_L(t)$ with a trivial 1-pole stable low-pass filter (pole at $f_c = \frac{f_n}{2\zeta} \approx 855\text{ Hz}$ on Y):

$$\frac{2\zeta}{\omega_n}\dot{u} + u = \frac{a_L}{\omega_n^2}, \qquad x_m(t) = x_L(t) + u(t)$$

**2D impact:** On the nominal reference spec, $2\zeta_x/\omega_x = 0.192\text{ ms}$ and $2\zeta_y/\omega_y = 0.186\text{ ms}$ happen to nearly match by coincidence. When X and Y damping diverge realistically (`X: 172.5 Hz, ζ = 0.05` vs. `Y: 111.2 Hz, ζ = 0.10` → `0.194 ms` skew) on a `45°` acute corner at `500 mm/s`:
- **Kelvin-Voigt exact inverse (`0.60 T`):** **`11.1 µm`** max 2D path error
- **Kalico ground-damped kernel on real KV belts (`0.60 T`):** **`51.1 µm`** (**4.6× worse**)

---

## 4. Hardware, Streaming, Observer & Friction Failure-Mode Matrix

All 17 scenarios run the same **`50,000 mm/s²` Y ramp (`500 mm/s`, `flatness 0.60 T`, matched `f_y = 111.2 Hz`)** through the coupled 25 kHz TMC4671 loop (`220 Hz` velocity BW unless noted):

| Scenario (`flatness 0.60 T`, KV belt) | Post-Move Ring | Load Trk Err* | Motor Err* | Peak PID `\|dIq\|` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Ideal continuous (exact, no quantization) | `0.70 µm` | `21.1 µm` (`2.9` synced) | `20.7 µm` | `8.6 mA` | Theoretical floor |
| **`4 kHz linear`, `4,096-line` (`16,384` counts/rev = `2.44 µm/cnt`, 4× stock ENCSTP)** | **`1.50 µm`** | `21.5 µm` | `20.5 µm` | **`65.5 mA`** | Cleanest real hardware (requires upgraded encoder) |
| `2 kHz linear`, `2,000-line` (`8,000` counts/rev = `5.0 µm/cnt`, 2× stock) [baseline] | `2.89 µm` | `22.8 µm` | `22.6 µm` | `140.2 mA` | Solid practical baseline (2× stock) |
| **`1 kHz linear`, `2,000-line` (`8,000` counts/rev = `5.0 µm/cnt`)** | **`3.16 µm`** | `23.4 µm` | `22.6 µm` | `137.2 mA` | Nearly identical to 2 kHz |
| **`2 kHz ZOH` (staircase, no interp)** | `3.22 µm` | `106.9 µm` | `104.7 µm` | **`600.5 mA`** | PID thrashes |
| **`1 kHz ZOH` (staircase, no interp)** | `3.51 µm` | **`226.1 µm`** | **`226.5 µm`** | **`1,292 mA`** | **Broken — must interpolate** |
| `2 kHz linear`, `1,000-line` (`4,000` counts/rev = `10 µm/cnt`, **stock Ouroboros ENCSTP**) | `5.83 µm` | `25.3 µm` | `25.0 µm` | `275.9 mA` | Stock ENCSTP quantization buzz hurts |
| `2 kHz linear`, 14-bit magnetic + `0.1°` INL | `1.88 µm` | `31.8 µm` | `31.4 µm` | `66.3 mA` | Low ring, `~10 µm` periodic ripple |
| `2 kHz linear`, `+100 µs` / `+300 µs` clock skew | `2.88 µm` | `37.2` / **`136.4 µm`** | `34.8` / `134.5 µm` | `140.0 mA` | Keep clock sync `< 50 µs` |
| **Naive `600 Hz` LPF on encoder vel (`265 µs` lag)** | `3.88 µm` | **`56.3 µm`** | **`52.0 µm`** | `163.5 mA` | Use TMC4671 edge-period meter |
| Soft servo (`100 Hz` BW) | `10.86 µm` | `24.6 µm` | `23.3 µm` | `56.7 mA` | Too soft for peak rejection |
| **Internal MCU FF only (no torque FF, `0.5 ms` lag)** | **`52.17 µm`** | **`179.9 µm`** | **`146.9 µm`** | **`1,026 mA`** | Validates Kalico `0.8×` penalty |
| `2.0 N` MGN9H rail friction (unmodeled) | `1.42 µm` | `14.0 µm` | `19.7 µm` | `154.2 mA` | Slightly helps damp ringing |
| `2.0 N` MGN9H rail friction (`+ friction FF`) | `2.37 µm` | `16.7 µm` | `22.5 µm` | `137.4 mA` | Clean, optional |
| **2nd mode: `2020` frame `73.9 Hz` (25% share)** | **`66.68 µm`** | **`142.8 µm`** | `22.6 µm` | `140.2 mA` | Swamps 1-mode belt compensator |
| **2nd mode: `3030` frame `111.2 Hz` (12% share)** | **`6.90 µm`** | `36.3 µm` | `22.6 µm` | `140.2 mA` | 10× cleaner |

*\*Raw un-synced tracking/motor columns include a fixed 1-tick (`40 µs × 500 mm/s = 20 µm`) discrete integration offset; relative deltas between rows are exact.*  
*Damping mismatch (`±30%` on $\zeta_y$, `0.0455..0.0845`) barely moved post-move ringing (`2.9 → 3.7 µm`).*

---

## 5. Full 2D CoreXY Paths, Frequency-Error Asymmetry & 48 V Electrical Budget

### 5.1 2D Path Geometric Error (`300 mm/s`, Klipper Look-Ahead, Matched Plant)

| 2D Feature (`path_features`) | Stock `MZV` (`39.3k`) | `KV 1.00 T` (`50k`) | `KV 0.60 T` (`50k`) | **`KV 0.60 T` (`60k`)** |
| :--- | :---: | :---: | :---: | :---: |
| `square 20 mm` | `19.8 µm` | `19.5 µm` | `8.8 µm` | **`9.6 µm`** |
| `acute corner (45°)` | `37.9 µm` | `19.6 µm` | `11.2 µm` | **`13.7 µm`** |
| `notch 1 mm in a wall` | `23.2 µm` | `22.6 µm` | `10.1 µm` | **`10.5 µm`** |
| `staircase 0.5 mm` | `25.1 µm` | `24.0 µm` | `11.0 µm` | **`14.2 µm`** |
| `circle r 1.5 mm, 3 laps` | `26.3 µm` | `14.4 µm` | `7.4 µm` | **`9.6 µm`** |

### 5.2 Asymmetric Frequency-Error Cliff (Never Tune Above $f_{\text{true}}$!)

| Feature & True Belt Error (`df`) | Stock `MZV` (`39.3k`) | `KV 1.00 T` (`50k`) | `KV 0.70 T` (`50k`) | `KV 0.60 T` (`50k`) |
| :--- | :---: | :---: | :---: | :---: |
| `notch 1 mm` (`df = -5%`, softer belt) | `18.8 µm` | `24.5 µm` | `29.4 µm` | **`32.0 µm`** *(worse than MZV)* |
| `notch 1 mm` (`df = -3%`) | `20.8 µm` | `22.8 µm` | **`19.2 µm`** | **`20.4 µm`** *(matches/beats MZV)* |
| `notch 1 mm` (`df = +3%`, stiffer belt) | `25.6 µm` | `25.9 µm` | `16.6 µm` | **`14.4 µm`** |
| `notch 1 mm` (`df = +5%`, stiffer belt) | `27.1 µm` | `29.0 µm` | `21.0 µm` | **`18.2 µm`** *(still beats MZV)* |

**Operational rule:** Under-estimating $f_0$ by `~1%` is far safer than over-estimating it; over-estimating $f_0$ by `5%` over-drives a softer belt during the pre-kick and degrades fine notches past stock MZV.

### 5.3 48 V Bus & Ouroboros `ENCSTP` Electrical Budget (`flatness 0.60 T`, 4× AWD)

| Accel (mm/s²) | Speed | Move | Peak `a_mot` | Peak `Iq` / motor | % of `3.54 A` peak | Peak `Vq` (R + L·dI/dt + BEMF) | % of `44.2 V` usable |
|---:|---:|---|---:|---:|---:|---:|---:|
| `50,000` | `500 mm/s` | `0.2 mm` micro-infill | `49,160` (`0.98×`) | `0.39 A` | `11.0%` | `1.7 V` | `3.8%` |
| `50,000` | `800 mm/s` | `40 mm` ramp | `50,000` (`1.00×`) | `0.84 A` | `23.8%` | `20.1 V` | `45.5%` |
| `65,000` | `800 mm/s` | `40 mm` ramp | `65,000` (`1.00×`) | `1.09 A` | `30.9%` | `20.1 V` | `45.5%` |
| `80,000` | `800 mm/s` | `40 mm` ramp | `80,000` (`1.00×`) | `1.31 A` | `37.2%` | `20.1 V` | `45.5%` |
| **`100,000`** | **`1,000 mm/s`** | `50 mm` ramp | **`100,000`** | **`1.60 A`** | **`45.3%`** | **`25.3 V`** | **`57.4%`** |

*(L1 motor-accel amplification > `1.0×` only appears on sub-5 ms micro-reversals at `0.55 T`, e.g., `1.23×` = `61.7k` on `0.2 mm` infill @ `50k`, still only `0.41 A` peak.)*

---

## 6. Exact 3-Spring Closed-Loop AWD Belt Ring & Nonlinear Slack Ceiling

PrintSim's 3D Monolith AWD belt graph shows Belt A active spans shift from **`331 mm / 331 mm`** (50/50) at bed center to **`466 mm / 196 mm`** (**70/30**, reaching ~75/25 at `Y = 25 mm`) near the front edge. Modelling Belt A as an exact **unilateral 3-spring loop** ($T_i = \max(0, T_0 \pm \Delta T_i)$ for front, rear, and return spans) driven by two independent TMC4671 motors (`A_front`, `A_rear`) at `Y = 25 mm` (`75/25` stiffness split, local `f_edge = 128.4 Hz`):

### 6.1 Three AWD `host_table` Load-Sharing Strategies (`9 mm @ 65 N`, `Y = 25 mm`)

| Strategy (`Y = 25 mm`, `75/25` spans) | Ring (`50k` / `80k`) | Peak PID `F / R` (`50k`) | Peak PID `F / R` (`80k`) | `T_min` F / R / Ret (`80k`) |
| :--- | :---: | :---: | :---: | :---: |
| **A.** Naive equal 50/50 `tau_FF`, equal `x_mot` | `2.75` / `7.50 µm` | `117 / 134 mA` | `183 / 193 mA` | `44.1 / 56.2 / 62.5 N` |
| **B. Span-weighted `tau_FF(x, y)` (75/25), equal `x_mot`** | **`0.78` / `2.08 µm`** | **`15 / 14 mA`** | **`25 / 23 mA`** | `43.4 / 57.8 / 64.9 N` |
| **C. Active diff pre-stretch (`x_mr ≠ x_mf`, 50/50 tension)** | **`0.52` / `1.39 µm`** | `10 / 23 mA` | `21 / 37 mA` | **`50.6 / 50.7 / 53.4 N`** |

- **Strategy B (free software win):** Split load torque by instantaneous span stiffness $w_f = \frac{k_f}{k_f + k_r}$, $w_r = \frac{k_r}{k_f + k_r}$. Cuts edge PID fighting **8×** and ringing **3.6×** with zero extra current or return-span stress.
- **Strategy C (optional extreme-edge/low-tension mode):** Command a tiny differential pre-stretch $x_{m,f} = x_L + \frac{0.5}{w_f} u$, $x_{m,r} = x_L + \frac{0.5}{w_r} u$ and add $\mp r\,k_{\text{ret}}(x_{m,r} - x_{m,f})$ to $\tau_{\text{FF},f/r}$.

### 6.2 Nonlinear Belt-Slack Sweep (`50k → 200k` at Front Edge `Y = 25 mm`)

| Accel (mm/s²) | `9 mm @ 65 N` — Strat B `T_min` (F/R) | `9 mm @ 65 N` — Strat C `T_min` (F/R/Ret) | Strat C Rear `Iq` | `12 mm @ 85 N` — Strat B `T_min` (F/R) |
|---:|---:|---:|---:|---:|
| `50,000` | `51.5 / 60.5 N` | `56.0 / 56.0 / 57.7 N` | `1.08 A` | `71.5 / 80.5 N` |
| `110,000` | `35.3 / 55.1 N` | `45.2 / 45.2 / 49.0 N` | `2.38 A` | `55.3 / 75.1 N` |
| `140,000` | `27.2 / 52.4 N` | `39.8 / 40.0 / 44.7 N` | `3.03 A` | `47.1 / 72.4 N` |
| `170,000` | `19.2 / 49.7 N` | `34.4 / 34.7 / 40.6 N` | **`3.54 A` (sat)** | `39.1 / 69.6 N` |
| `200,000` | `11.2 / 47.0 N` | `29.0 / 29.4 / 36.3 N` | `3.54 A` (sat) | `31.1 / 66.9 N` |

**Takeaway:** With a `717 g` Y gantry on 4× AWD, `9 mm @ 65 N` will not go slack anywhere in `50k–140k`. Strategy C shines mainly if running lower static pretension (`40–45 N`) or a much heavier direct-drive gantry.

---

## 7. Two-Mode Flatness `host_table` (`2020` Frame Rescue) vs. `3030` Frame

Using a $C^4$-smooth decic bell $(1 - 4\tau^2)^5$, exact stable inversion of the series nozzle-frame mode $(1 - s) + s\,G_{\text{frame}}(s)$, and the KV belt inverse (`50k Y`, `2 kHz linear`, `2,000-line / 8,000 counts/rev`):

| Configuration (`50k Y @ 500 mm/s`) | Peak `a_mot` | Peak `Iq` | Corner Rounding (`Dev vs cmd`) | Ring (`0%`) | Ring (`-5% f2`) | Ring (`-3% f1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2020` frame (`73.9 Hz`, 25%) + **1-mode** (`0.60 T1`) | `50,000` | `0.84 A` | `122.6 µm` | **`66.68 µm`** | `94.43 µm` | `73.98 µm` |
| `2020` frame (`73.9 Hz`, 25%) + **2-mode** (`0.85 T2`) | `47,083` | `0.77 A` | **`114.9 µm`** | **`3.02 µm`** | **`19.11 µm`** | `4.13 µm` |
| `3030` frame (`111.2 Hz`, 12%) + **1-mode** (`0.60 T1`) | `50,000` | `0.84 A` | **`28.6 µm`** | `6.90 µm` | `5.41 µm` | `7.89 µm` |
| **`3030` frame (`111.2 Hz`, 12%) + 2-mode (`0.85 T2`)** | `50,619` | `0.82 A` | `63.8 µm` | **`2.83 µm`** | **`4.15 µm`** | **`4.00 µm`** |

**Verdict:** Two-mode `host_table` rescues an existing `2020` frame by **22×** on ringing (`66.7 → 3.0 µm`) at *lower* motor current, but pays a **4× corner-rounding penalty** (`115 µm` vs. `28.6 µm`) and jumps to `19.1 µm` if the `73.9 Hz` portal mode shifts `-5%`. Upgrading to `3030` extrusions remains strictly superior for fine detail.

---

## 8. Impedance-Matched TMC4671 Active Belt Damping (Zero-Mass Electronic TMD)

### 8.1 Why Custom Bandpass / Ohnishi DOB Dampers Failed

Adding a secondary bandpass `Iq_PID` or Ohnishi Disturbance Observer (DOB) loop on top of the TMC4671 velocity PID proved fragile: phase lag near `111 Hz` either turned feedback into a virtual spring (`+90°` phase cut `-8%` ringing by 44% while making `+8%` ringing 61% *worse*) or degraded stability under encoder quantization.

### 8.2 The Breakthrough: Velocity-Loop Impedance Matching

A standard TMC4671 velocity P-loop $F_{\text{motor}} = -B_{\text{servo}} v_m$ **is already an unconditionally passive mechanical damper to ground** with viscous impedance:

$$B_{\text{servo}} = m_{\text{rot}} \cdot 2\pi f_{\text{BW}}$$

Because `host_table` supplies 99% of motion torque via `0x65`/`0x67`, **you no longer need to crank PID bandwidth to `500–1,200 Hz` for tracking.** Tuning $B_{\text{servo}}$ near the belt's characteristic wave impedance $Z_{0,y} = m_y \omega_y = \mathbf{501\text{ N}\cdot\text{s/m}}$ (`f_BW ≈ 140–220 Hz`, $B_{\text{servo}} \approx 1.4\text{–}2.2 \times Z_0$) turns all 4 rotors into zero-mass electronic shock absorbers dissipating belt ringing into the 48 V bus:

| TMC4671 Vel BW | $B_{\text{servo}}$ | `df = 0%` Ring | `df = -8%` Ring (`@ 15 ms`) | $\zeta_{\text{eff}}$ (`-8%`) | `df = +8%` Ring (`@ 15 ms`) | $\zeta_{\text{eff}}$ (`+8%`) |
|---:|---:|---:|---:|---:|---:|---:|
| `80 Hz` (too soft) | `407 N·s/m` | `2.76 µm` | `2.73` (`1.15`) µm | `0.129` | `4.76` (`1.31`) µm | `0.047` |
| **`120 Hz` (matched)** | `610 N·s/m` | `2.22 µm` | `3.25` (**`0.68`**) µm | **`0.159`** | `5.08` (**`0.95`**) µm | **`0.167`** |
| **`160 Hz` (matched)** | `814 N·s/m` | `1.46 µm` | `6.55` (**`0.96`**) µm | **`0.201`** | `5.84` (**`0.57`**) µm | **`0.192`** |
| **`220 Hz` (sweet spot)** | `1,119 N·s/m` | **`0.70 µm`** | `8.35` (`1.88`) µm | `0.119` | `5.15` (**`0.76`**) µm | `0.156` |
| `500 Hz` (over-stiff) | `2,543 N·s/m` | `0.11 µm` | `2.92` (`1.86`) µm | **`0.042`** | `6.73` (**`3.44`**) µm | **`0.050`** |
| `1,200 Hz` (concrete wall) | `6,102 N·s/m` | `0.03 µm` | `3.44` (`1.94`) µm | **`0.053`** | `7.28` (**`3.48`**) µm | **`0.054`** |

With realistic `2.0 N` MGN9H rail friction + `4,096-line` (`16,384` counts/rev) encoder + `15 mA` ADC noise included, **`160–220 Hz` velocity BW holds the 15 ms ghosting tail to `0.1–0.4 µm` across the entire `-8% .. +8%` mismatch range**, whereas `400 Hz` lets `1.1 µm` ringing persist.

**Closed-form TMC4671 tuning target (per axis):**

$$f_{\text{BW,vel}} \approx \frac{\kappa \, m_{\text{axis}} f_{\text{belt}}}{m_{\text{rot}}}, \qquad \kappa \in [1.4, 2.2], \qquad f_{\text{BW,pos}} \approx \frac{f_{\text{BW,vel}}}{3.5}$$

For Y (`717 g`, `111.2 Hz`, `m_rot = 809 g`): **`f_BW,vel ≈ 140–220 Hz`**, **`f_BW,pos ≈ 40–63 Hz`**.

---

## 9. 5-Point Physics-Shaped Bed Map, `65 °C` Chamber Heat-Soak & Online $I_q$ Telemetry

### 9.1 5-Point Physics-Shaped Map vs. 25-Point ADXL Grid (PrintSim 3D Stiffness Grid)

Fitting just **4 physical compliance terms** (`1/k_belt_geom(x,y)`, base frame compliance, Y gradient, X-beam bend) to **5 ADXL calibration points** (4 corners + center — 5× faster than a 25-point grid) on PrintSim's `25 °C` and `65 °C` assemblies (`pretension_set_temp_c = 25 °C`):

- True `25 °C` Y span: `120.16 .. 132.77 Hz` (`±4.96%` half-spread).
- PrintSim `25 °C → 65 °C` net shift: **`+0.59%`** (aluminum 6063 frame expansion at `23 ppm/K` outpaces fiberglass cord at `~5 ppm/K`, slightly raising tension and largely offsetting PU tooth softening; long-term belt creep can still add `-3%` to `-6%` drift).

| Bed Mapping & Drift-Tracking Strategy | Worst Error (`25 °C`) | Worst Error (`65 °C`) | Calibration Points |
| :--- | :---: | :---: | :---: |
| 1. Unmapped (single center ADXL) | `9.49%` | `9.81%` | `1 pt` |
| 2. Static 5×5 ADXL grid (cold) | `0.76%` | `1.34%` | `25 pts` |
| **3. 5-Point Physics-Shaped Map (4 corners + center)** | **`1.24%`** | `2.06%` | **`5 pts`** |
| **4. 5-Pt Physics Map + Online $I_q$ Auto-Trim** | `1.24%` | `1.67%` median (`p95 2.82%`) | `5 pts + Iq` |

### 9.2 Online TMC4671 $I_q$ Residual Estimator (`y = Iq_meas − Iq_FF` @ `1 kHz`)

Clean per-motor signal amplitude at `50k Y` (`1.00 T`): `±1% df → 3.0–5.4 mA`, `±3% → 6.4–11.0 mA`, `±5% → 12.6–16.4 mA` (4× summed across AWD motors).

Under harsh disturbances (`15 mA RMS` ADC noise/motor, `2,000-line / 8,000-count` quantization = `140 mA` peak buzz, `2.0 N` MGN9H rail friction, `10 mN·m` uncalibrated motor cogging at random starting rotor phases), iterative 3-parameter RLS (`[df, dzeta, F_fric]` over 20-move batches ≈ 1–2 s):

| True Belt Freq Error | Start Err | Iter 1 (20 moves) | Iter 2 (40 moves) | Iter 3 (60 moves) | Recovered Rail Friction (true `2.00 N`) |
|---:|---:|---:|---:|---:|---:|
| `-6.0%` (`104.5 Hz`) | `+6.38%` | `+1.47%` | **`-0.73%`** | `-1.64%` | `1.82 N` |
| `-3.0%` (`107.9 Hz`) | `+3.09%` | **`-0.47%`** | `-2.24%` | `-1.48%` | `2.01 N` |
| `0.0%` (`111.2 Hz`) | `0.00%` | `-0.85%` | `-1.91%` | `-0.85%` | `1.95 N` |
| `+3.0%` (`114.6 Hz`) | `-2.91%` | `-0.85%` | `-1.07%` | **`-0.31%`** | `1.99 N` |
| `+6.0%` (`117.9 Hz`) | `-5.66%` | `-2.24%` | `-1.54%` | **`+0.20%`** | `1.96 N` |

**Design rule:** Single-move adaptation is too noisy (`±2.5–3.1%` std), but 20–60 move batch RLS reliably tracks `> 1.5%` belt creep/drift down to a **`±0.8–1.5%` floor** with zero external sensors. Gate automatic map updates with a **`±1.5%` deadband** (or heavy `100+` move exponential smoothing) and upgrade to **`4,096-line` (`16,384` counts/rev, 4× stock Ouroboros `ENCSTP`) optical encoders** to cut the quantization floor (`276 mA` stock → `140 mA` @ 2× → `65 mA` @ 4×).

### 9.3 AWD Differential $I_q$ Telemetry (Clean DC Diagnostics @ `50k Y`)

| Physical Asymmetry (`50,000 mm/s²` Y move) | Diff Belt Force | Per-Motor `\|Iq_1 − Iq_2\|` | SNR vs. `7.5 mA` Noise |
| :--- | :---: | :---: | :---: |
| Belt A vs. Belt B: `5%` stiffness mismatch (~10% tension) | `0.90 N` | **`18.3 mA`** | `2.4×` (trivial over 1 s) |
| Belt A vs. Belt B: `10%` stiffness mismatch | `1.79 N` | **`36.7 mA`** | `4.9×` |
| **Front vs. Rear motor on same belt** (`Y = 25` vs. `275 mm`, 70/30) | `7.17 N` | **`293.3 mA`** | **`39×`** |

---

## 10. Practical Wire Protocol & STM32H723 / TMC4671 Implementation Blueprint

### 10.1 Adaptive Piecewise-Linear (PWL) Wire Compression (`75 ms` Double-Ramp Burst, `50k Y`, `0.60 T`)

| Wire Format (`12 B/knot/motor`, 4 AWD motors) | Knots (`75 ms`) | Effective Rate / Motor | Peak 4-Motor BW | Max `x` Chord Err | Max `Iq` Chord Err |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fixed `2 kHz` linear | `158` | `2,000 Hz` | `93.8 KB/s` | `1.44 µm` | `11.4 mA` |
| Fixed `1 kHz` linear | `76` | `1,000 Hz` | `46.9 KB/s` | `6.24 µm` | `37.0 mA` |
| **Adaptive PWL (`1.0 µm / 10 mA` tol)** | **`68`** | `907 Hz` peak (`~300 Hz` print avg) | **`42.5 KB/s` peak** | **`1.00 µm`** | **`9.5 mA`** |
| **Adaptive PWL (`0.5 µm / 5 mA` tol)** | `98` | `1,307 Hz` peak | `61.2 KB/s` peak | **`0.50 µm`** | **`4.8 mA`** |

### 10.2 Recommended Knot Packet & MCU State Machine (Ouroboros STM32H723)

- **Compact 12-byte knot per motor channel:**
  - `dt_us` (`uint16`, `1..65535 µs` delta to next knot; `0` = hold/cruise sentinel)
  - `pos_target` (`int32`, encoder ticks or `1/256` mm fixed-point — matches TMC4671 `PID_POSITION_TARGET` `0x6B`)
  - `vel_ff` (`int16`, scaled RPM / electrical velocity — written to TMC4671 `PID_VELOCITY_TARGET` / offset `0x67`)
  - `iq_ff` (`int16`, `mA` or TMC4671 `s16` flux/torque units — written to TMC4671 `PID_TORQUE_FLUX_OFFSET` `0x65`, pre-led by `~70 µs` current-loop delay)
  - `flags` (`uint16`, CRC/seq bits + active-move bit for bulk telemetry capture)
- **Ring-buffer RAM:** `100 ms` look-ahead × `100` knots × `12 B` × `2` motors/board = **`2.4 KB` SRAM** (`0.4%` of STM32H723's `564 KB` SRAM).
- **Clock sync & interpolation:** Interpolate `pos_target`, `vel_ff`, and `iq_ff` linearly inside the MCU `4–10 kHz` (or `25 kHz` PWM sync) ISR using Klipper's synchronized MCU clock (maintain `< 50 µs` inter-board skew across the two Ouroboros boards!).
- **Safe fault / buffer-underrun ramp-down:** If the knot ring buffer runs empty or a host fault arrives mid-move, immediately zero `iq_ff` (`0x65`), hold last valid `pos_target`, and let the impedance-matched `160–220 Hz` TMC4671 velocity/position loop smoothly arrest the rotor with zero violent kick.
- **Recommended Hardware Checklist Before Writing Firmware:**
  1. **Encoders:** Stock Ouroboros `ENCSTP` **`1,000-line` (`4,000` counts/rev = `10.0 µm/cnt`)** differential ABZ optical encoders **do NOT cap usable acceleration** when paired with `140–180 Hz` impedance-matched velocity BW (§11). Upgrading to **`4,096-line` (`16,384` counts/rev = `2.44 µm/cnt`, 4× stock — the stock motor does NOT meet this)** is optional: it cuts quantization PID buzz ~4× (`206–293 mA` → `53–69 mA`) and speeds up online $I_q$ frequency drift averaging ~4×.
  2. **USB-C per Ouroboros board** (or `2+ Mbps` CAN-FD if sharing one bus with Adaptive PWL).
  3. **TMC4671 hardware edge-period velocity meter** (never a `< 1 kHz` LPF inside the velocity loop).
  4. **Impedance-matched velocity PID (`140–180 Hz` on stock `1,000-line` encoders; `160–220 Hz` on `4,096-line`)** + **Span-Weighted AWD `tau_FF(x, y)`** + **Kelvin-Voigt 1-pole stretch filter** + **5-Point Physics-Shaped Belt Map** (`-1%` conservative frequency bias).

---

## 11. Revised Achievable Acceleration Forecast: Fixed Frame + 9 mm Belts + Stock `1,000-line` Encoders

Re-run directly on [dual_ouroboros_reference_spec.yaml](dual_ouroboros_reference_spec.yaml) (`9 mm` fiberglass GT2 @ `65 N`, `belt_span` 11×11 spread, **stock Ouroboros `ENCSTP` `1,000-line / 4,000-count` encoders**). All figures below are **simulated, not hardware-verified**.

### 11.1 PrintSim Kalico Evaluator (Real Modal 2nd Mode Included)

Once the open-front-portal racking mode (`73.9 Hz`) is eliminated — either keeping `2020` extrusions with `front_brace: cnc_portal_frame` or upgrading to `extrusion_3030` — PrintSim's actual dominant second Y mode at the nozzle moves up to **`204–216 Hz` with only `6–8%` nozzle share** (beam yaw):

| Configuration (`9 mm` FG @ `65 N`, stock `1,000-line` encoders) | Global Fund. | Real 2nd Y Mode @ Nozzle | As-Built Stock MZV (X / Y) | Kalico `host_table` `±3.0%` Map (X / Y) | Kalico `host_table` `±2.0%` 5-Pt Map (X / Y) | Kalico `host_table` `±1.5%` Map (X / Y) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2020` + `front_brace: cnc_portal_frame`** | `108.4 Hz` | `204.4 Hz` (`6.1%`) | `92,800` / **`39,300`** | `140,318` / **`50,646`** | `178,510` / **`58,918`** | `183,319` / **`61,779`** |
| **`extrusion_3030`** *(Y belt `116.0 Hz`)* | `111.2 Hz` | `216.0 Hz` (`8.3%`) | `98,300` / **`41,800`** | `148,893` / **`52,500`** | `187,146` / **`60,882`** | `197,487` / **`63,926`** |

### 11.2 Coupled 25 kHz 2D CoreXY Path-Hold Check (`extrusion_3030`, Real `216 Hz / 8.3%` 2nd Mode, Stock `1,000-line` Encoders)

Running the full software stack (`KV stretch filter` + `2 kHz linear host_table` + `-1%` freq bias + `180 Hz` impedance-matched FOC + `2.0 N` MGN9H rail friction + `15 mA` ADC noise) against `3030` stock MZV (`41,800 mm/s²`) across `square 20 mm`, `45° acute corner`, `1 mm wall notch`, and `0.5 mm staircase`:

| Map Residual & Window (`extrusion_3030`, stock `1,000-line` encoders) | Coupled 2D Path-Hold Ceiling (Y) | Gain vs. `41.8k` Stock MZV | Limiting Feature |
| :--- | :---: | :---: | :--- |
| `±3.0%` map (`0.80 T`, `180 Hz` FOC) | **`60,000 mm/s²`** | `1.44×` | `notch 1 mm` (`28.1 > 27.9 µm` @ `65k`) |
| `±2.0%` 5-point physics map (`0.65 T`, `180 Hz` FOC) | **`80,000 mm/s²`** | `1.91×` | `notch 1 mm` (`28.3 > 27.9 µm` @ `85k`) |
| `±1.5%` map (`0.60 T`, `180 Hz` FOC) | **`85,000+ mm/s²`** | `2.03×` | Maxed out test sweep (`85k`) |

### 11.3 Stock `1,000-line` (`10.0 µm/cnt`) vs. Upgraded `4,096-line` (`2.44 µm/cnt`) Encoder Trade-Off (`50k Y`, `3030`, `2.0 N` Friction)

| Velocity Loop BW | Encoder Resolution | Ringing (`0%` err) | Ringing (`-5%` err) | Peak PID Quantization Buzz `\|dIq\|` | Practical Notes |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `120 Hz` | `1,000-line` (stock) / `4,096-line` | `5.85` / `7.91 µm` | `5.84` / `8.55 µm` | `154` / `56 mA` | Slightly too soft for minimum peak ring |
| **`160 Hz`** | **`1,000-line` (stock)** / `4,096-line` | **`2.46`** / `3.95 µm` | **`1.44`** / `3.79 µm` | **`206`** / `53 mA` | **Sweet spot for stock `1,000-line` encoders** |
| `220 Hz` | `1,000-line` (stock) / `4,096-line` | `1.07` / `1.90 µm` | `0.89` / `1.51 µm` | `293` / `69 mA` | Higher audible FOC buzz on stock `1,000-line` |

**Practical Summary (Fixed Frame + `9 mm` Belts + Stock `1,000-line` Encoders):**
- **Day-1 guaranteed (stock MZV, zero new firmware):** **`~39–42k Y / ~93–98k X`**
- **Realistic Kalico `host_table` + map target:** **`~51–61k Y / ~140–187k X`** (PrintSim conservative `whole_chain` / `fine_detail` baseline)
- **Upper theoretical coupled-FOC ceiling:** **`~60–80k Y`** (if the full KV + impedance-matched FOC + 5-point physics map holds on hardware, before extruder PA lag and part cooling dominate)
- **Keeping stock `1,000-line` encoders** preserves full acceleration; its only costs are ~4× higher quantization current ripple (`~206 mA` @ `160 Hz` BW — tune velocity BW to `140–180 Hz` to curb audible FOC whine), ~4× more print moves (`~80–150`) needed for online $I_q$ frequency drift averaging (DC AWD differential $I_q$ is unaffected), and a `±5 µm` static pulley step (invisible on FDM extrusion).
- **Bolt-on belt-counter hardware (smart idlers, linear axis encoders for accel, load-cell tensioners, bolt-on TMDs) is unnecessary** on this build once the frame mode is fixed and the software stack is in place.

---

## 12. Phase 3C Rust `FOCI.rs` (`ouroboros-fw`) FIL Parity Harness

Implemented in [`src/printsim/sil/foci_fil.py`](../src/printsim/sil/foci_fil.py) (verified by [`tests/test_sil_foci_fil.py`](../tests/test_sil_foci_fil.py)) to validate the optional Phase 3C Rust/RTIC `FOCI.rs` (`ouroboros-fw`, STM32H723ZG) MCU backend against Kalico's real host-compiled C-ISR (`src/tmc4671_sync.c` via `CompiledSyncISR`, with a deterministic pure-Python fallback for CI and an optional `cargo`/native FFI hook when a local `foci` repo is present). **All parity figures below are simulated, not hardware-verified.**

### 12.1 Wire Formats Locked in the Harness

- **`host_table` 12-byte PWL Knot (`<HihhH`, little-endian, packed):**
  `[dt_us: u16, pos_target: i32, vel_ff: i16, iq_ff: i16, flags: u16]` where `flags` packs control bits (`ACTIVE_MOVE`, `HOLD_SENTINEL`, `END_OF_MOVE`, `RESET_EPOCH` in bits `0..3`), a 4-bit rolling sequence counter (`bits 4..7`), and `CRC-8/SMBUS` (`bits 8..15`) over the preceding 11 bytes. Ring buffer budget: `100` knots × `12 B` × `2` motors/board = **`2,400 B` SRAM** (`0.42%` of STM32H723's `564 KB` SRAM).
- **`foci-trace` 26-byte USB Telemetry Frame (`<HBBQhhiHHH`):**
  `[magic=0xF0C1: u16, motor_id: u8, version=1: u8, timestamp_us: u64, iq_meas_ma: i16, iq_ff_ma: i16, pos_err_0p1um: i32, v_bus_mv: u16, fault_flags: u16, crc16_ccitt: u16]`. Adapters (`frames_to_iq_logger_samples`, `feed_frames_to_crash_guard`, `feed_frames_to_rls_drift`) feed decoded frames directly into Kalico's Phase 5 `tmc4671_iq_logger`, `tmc4671_crash_guard`, and `tmc4671_rls_drift`.

### 12.2 Simulated C-ISR vs. FOCI Parity (`80,000 mm/s²` Y @ `300 mm/s`, `2 kHz` Sync)

| Parity Check (`compare_c_vs_foci_parity`) | Real C Klipper (`CompiledSyncISR`) | Rust FOCI (`FociOuroborosSim`) | Delta / Verdict |
| :--- | :---: | :---: | :---: |
| Nominal 80k Y post-move ringing | `4.61 µm` | `4.67 µm` | `Δ = 0.05 µm`, max `Δpos = 3.46 µm` (`0.73 µm` RMS) — **PASS** |
| Peak motor current (`Iq`) & bus (`Vq`) | `1.05 A` / `9.44 V` | `1.07 A` / `7.72 V` | `ΔIq = 0.025 A`, `0` CRC errors, `2,400 B` SRAM — **PASS** |
| Mid-move USB underrun ramp-down | `1,033 mA → 0` in `3.00 ms` (`0` shutdowns) | `1,032 mA → 0` in `3.04 ms` (`0` shutdowns) | `Δt = 0.04 ms`, monotonic, `pos_target` held, `TRACE_FAULT_UNDERRUN` set — **PASS** |
| Katapult rollback (`0x08020000`, STM32H723ZG) | `kalico/tmc4671_sync.c` | `foci-rs/ouroboros-fw` | Zero host config changes, identical `0x65`/`0x67`/`0x68`/`0x6B`/`0x63` map & `foc_ff_source: internal` fallback — **PASS** |


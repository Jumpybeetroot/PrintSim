# 07 — Mounting (Feet, Ballast, Suspension) and Belt Refinements

Scope: how the printer's mount and extra frame mass change the synthesized input-shaper result,
the `suspended_lines` mount, and two belt refinements (hot-chamber tension rise, CoreXY A/B
tension mismatch). Code: `fea/modal.py`, `geometry/builder.py`, `fea/components.py`,
`kinematics/solvers.py`, `schema/printer.py`, `schema/overrides.py`.
Tests: `tests/test_mounting_and_belt_refinements.py`.

## 1. Mount-mode coupling (replaces the B-14 feet heuristic)

A printer on compliant feet or lines has six whole-printer rigid-body modes (two sway, yaw,
bounce, two rock). The FE model already contains them, because the feet are springs. What was
missing was how they act on a drive axis that resonates far above them.

The static nozzle-to-bed compliance on a compliant mount is the complete modal sum
`c_static = Σ_k R_k`, with `R_k = φ_rel,k (φ_kᵀF) / (m_gen,k ω_k²)`. A mount mode well below the
axis resonance does not respond quasi-statically there, and the frame it releases recoils against
the moving mass. For each mount mode (at least 50% of its strain energy in the mount springs):

| Quantity | Expression |
| :--- | :--- |
| Decoupling factor | `d(r) = r⁴ / (1 + r⁴)`, `r = f_axis / f_mount` |
| Grounded elastic compliance floor | `c_fixed_base` via exact Woodbury Schur complement grounding `mount_base_node_ids` (`< 1 ms`, reusing `K_ff` LU) |
| Inertia-relieved compliance | `c_dyn = max(c_fixed_base, c_static − Σ_mount R_k d(r_k))` |
| Rigid-body recoil inertance | `A_k = (φ_rb,k)² / m_gen,k` [1/kg], with `φ_rb,k = φ_kᵀF − c_car_rel · φ_k` (exact `φ_kᵀF` when frame is rigid) |
| Reduced moving mass | `m_red = m (1 − m Σ_mount A_k d(r_k))` |
| Axis frequency | `f = 1 / (2π √(m_red (c_dyn + c_drive)))`, fixed-point on `r_k` |

`d(r)` is the regularised limit of the undamped receptance factor `1/(1 − r²)`: 0 when the mount
is stiff compared with the axis (quasi-static spring, the old series-compliance picture), 1 when
the frame is inertially free. The singularity at `r = 1` is removed because the mount mode is
drawn as its own peak. For a rigid frame of mass `M_f`, `c_car_rel · φ_k = 0`, `A = 1/(M_f + m)`,
and the result is the textbook two-body value `f = f_fixed √(1 + m/M_f)`. Flooring `c_dyn ≥ c_fixed_base`
(applied across nozzle, carriage, and custom ADXL sensor datums) removes spurious static foot-lift
warping on open-front paneled frames and top-line short-circuiting on `suspended_lines`, while
guaranteeing that hybridized bare-frame column racking inside low-Hz foot/bench modes (`u_feet_share ~ 0.65–0.71`
on unbraced 2020 extrusions) can never strip genuine elastic frame compliance below the identical
rigidly-bolted frame. Likewise, subtracting the elastic carriage-to-bed racking `c_car_rel · φ_k`
from `φ_kᵀF` in `A_k` prevents hybridized bare-frame bending from inflating whole-printer recoil
above the rigid-frame limit while preserving exact Parseval continuity on `recoil_only = True`
bed-sway hybrids. For bottom-mounted feet, only genuine positive
mount-rocking residues (`0 < R_k ≤ c_static`) are stripped, and hybridized cantilevered-bed modes
(`u_feet_share < 0.50` with `bed_ke_share > 0.35`, e.g., Voron 0.2 single-leadscrew bed sway at
37–44 Hz) are kept as elastic modes (`is_mount_mode = False`, `R_k = 0`) so an unpaired
negative/oversized bed-tilt residue cannot inflate or collapse `c_dyn`, while bed-sway hybrids
(`u_feet_share ≥ 0.15`, `ke_bed_raw < 0.80`, non-bed foot energy share `≥ 0.50`) still pass their
exact modal inertance `A_k` (`recoil_only = True`) into `solve_mount_coupled_axis` and
`compute_mount_coupled_damping` so whole-printer recoil stays continuous by Parseval's theorem as
frame mass shifts across the bed frequency. For top-hung `suspended_lines`, pure rigid-body pendulum modes
(`u_feet_share ≥ 0.85`) legitimately have `R_k < 0` because the bottom bed swings farther than the
top-hung nozzle; subtracting those negative residues restores the true free-free elastic compliance
`c_dyn` matching soft bottom isolators (`anti_vib_pads`).

All whole-printer rigid-body mount modes (`is_mount_mode`) are reported under `mounting_dynamics`
and excluded from the elastic `modes[]` list, `fundamental_freq_hz`, and `shaper_*.structural_freq_hz`
so mount sway/rocking never masquerades as a low frame-racking mode. In `solve_static_fea`, peak
inertial loads (`F_x`, `F_y`) on top-hung `suspended_lines` use exact d'Alembert inertia relief
(`apply_inertia_relief`: `f_ir = f − M R (Rᵀ M R)⁻¹ (Rᵀ f)`) so dynamic deflection is reacted by
distributed frame inertia rather than exiting statically through the top suspension lines, and
`evaluator.py` applies a mount-recoil & suspension-safety penalty in `scores.structural`.

Consequences (Voron Trident 300 preset, values move with the preset):

| Mount | Whole-printer modes | Frame recoil X / Y | Effective frequency vs bolted |
| :--- | :--- | :--- | :--- |
| `rigid_bolted` | none | 0 | reference |
| `rubber_feet` | 23–65 Hz | 5% / 10% | +5% |
| `hula_feet` (F8-22M + TPU) | 10–35 Hz | 6% / 11% | +6% |
| `sorbothane_50d` (1.5" hemi) | 8–26 Hz | 6% / 11% | +6% |
| `anti_vib_pads` (generic) | 11–32 Hz | 6% / 11% | +6% |
| `paver_on_foam` (18 kg) | 15–28 Hz | 4% / 8% | +4% |
| `suspended_lines` (paracord, 600 mm) | 0.64–7.3 Hz | 6% / 11% | +6% |

A heavier frame recoils less, so the result converges on the bolted case as mass is added.
`ModalResult.mounting_dynamics` reports the modes (each with its per-mode MSE `damping_ratio`),
the recoil ratio and coupled mount damping per axis, and the peak a toolhead accelerometer reads
for each mode, `m A_k ζ_main / ζ_mount_k` (using the actual drive-mode damping `ζ_main = shaper.damping_ratio`
and the mode's MSE `ζ_mount_k`). That peak is absolute motion: nozzle and bed move together in it,
which is why soft mounts can make accelerometer graphs look worse without changing prints (included
on carriage ADXL diagnostics and physical toolhead `accelerometer_source` graphs, excluded from the
default nozzle-to-bed relative response).

### 1.1 Viscoelastic mount damping & inertia-relieved structural MSE (2026-12-05)

Every `feet` CBUSH spring carries its viscoelastic loss factor $\eta_f = \tan\delta = 2\zeta_{\text{mount}}$
via `FastenerSpring.loss_factor_override` (`0.12` rubber, `0.56` Sorbothane/HULA, `0.28` paver-on-foam,
`0.015–0.15` suspension lines, overridable via `model_overrides.frame_feet.loss_factor`):

1. **Per-mode MSE (`_candidate_mode_zeta`, `exclude=()`)**: Hybrid elastic/rocking modes (5–49%
   foot strain energy) and rigid-body mount modes include isolator strain-energy dissipation
   directly, rather than discarding `"isolator"` energy.
2. **Inertia-relieved structural MSE (`structural_damping_by_load`)**: Each axis load blends
   `(1 − d̄_a) F_a + d̄_a F_{ir,a}` using the inertance-weighted mount decoupling `d̄_a` from
   `solve_mount_coupled_axis`, eliminating both static base-flex damping spikes on stiff frames
   with soft pads and top-line load-bypass collapse on `suspended_lines`, while converging smoothly
   to `rigid_bolted` as foot stiffness increases.
3. **Two-body coupled drive-mode damping (`compute_mount_coupled_damping`)**: Replaces the legacy
   flat catalog `feet_dd` additive offset (which leaked into `frame_damping_ratio` / `rcsa.py`
   while leaving drive-mode shaper damping unchanged) with the closed-form complex-stiffness
   two-body strain-energy shift:

   $$\mu_k = \frac{m A_k}{1 - m A_{\text{dyn}}}, \qquad \alpha_k = \frac{\mu_k r_k^2}{(r_k^2 - 1)^2 + (2(\zeta_{m,k} - \zeta_0))^2 + \mu_k r_k^2}, \qquad \Delta\zeta_{\text{mount}} = \sum_{k \in \text{mount}} \frac{\alpha_k}{1 + \sum_j \alpha_j}(\zeta_{m,k} - \zeta_0)$$

   Decoupled soft pads ($r_k \gg 1$) and stiff mounts ($r_k \ll 1$) vanish smoothly; heavy pavers
   reduce coupled damping relative to bare pads via lower recoil and higher $r_k$; coincident
   mount modes ($r_k \approx 1$) act as bounded damped absorbers without singularity.
4. **Mechatronics & ballbar parity (`fea/mechatronics.py`)**: `build_coupled_state_space` injects
   per-axis `coupled_damping_delta` (scaled by the elastic frame+belt+bracket share) onto the
   zero-steady-state-drag frame and belt damping matrices (`C_frame`, `C_belt`), keeping MIMO FRFs
   and time-domain ballbar corner ringing aligned with `modal.py` without introducing viscous drag
   to ground (`mean_radial_lag_um` unaffected).

### 1.2 Dedicated HULA vs Sorbothane 50D, frequency-dependent tan δ(f) & bench impedance

- **Hardware-specific isolators (`FRAME_FEET_CATALOG`, PrintDB `references/dynamics/benchtop-isolator-feet-stiffness`)**:
  `hula_feet` (`85 / 24 N/mm`, $\eta = 0.44$ @ 15 Hz, F8-22M steel thrust bearing resists tilt while 95A TPU decouples lateral sway) and `sorbothane_50d` (`45 / 18 N/mm`, Sorbothane Data Sheet 101 $\tan\delta(f) = 0.57 / 0.62 / 0.64 / 0.65$ at `5 / 15 / 30 / 50 Hz`) are split out from the generic `anti_vib_pads` preset.
- **Frequency-dependent viscoelastic loss & stiffening (`fea/components.py`)**:
  `isolator_loss_factor_at_freq(feet_cfg, freq_hz)` evaluates piecewise-linear $\tan\delta(f)$ at every FE eigenmode in `classify_elements(..., freq_hz=...)` (unless the user overrides `model_overrides.frame_feet.loss_factor`), and `isolator_dynamic_stiffness_scale(feet_cfg, freq_hz)` applies Sorbothane/Mason UK power-law stiffening $(f/f_{\text{ref}})^\alpha$ in transmissibility evaluations.
- **Workbench / table impedance, 2-DOF bench mass DOF & structure-borne noise transmissibility (`frame.bench_surface`, PrintDB `references/dynamics/bench-surface-impedance-and-transmissibility`)**:
  Optional `frame.bench_surface` (`rigid` default, `concrete_granite`, `heavy_workbench`, `wood_desk`, `light_table`) builds an explicit 2-DOF mount+tabletop FE stack (`printer corner -> feet spring -> bench corner (M_bench/n) -> bench spring -> ground`, with strain-free rigid-arm `bench_tie` springs uniting the tabletop corners and `role="bench"` excluded from printer BOM mass/cost; `suspended_lines` bypasses the table). This produces distinct bench-sway (`source="bench"`) and printer-on-bench (`source="feet"`/`"coupled"`) eigenmodes in `mounting_dynamics.rigid_body_modes`. `compute_mount_transmissibility` solves the 2-DOF viscoelastic complex-stiffness printer+bench system across the IEC 61672 A-weighted 80–600 Hz lateral+axial acoustic band, matching CNC Kitchen's Prusa MK2 benchmark (`67.7 -> 59.6 -> 57.5 -> 55.9 dB(A)`) and Monolith Discord zero-IS-shift / lower-table-noise reports (`@lembnau`, `@Sayomi`).
- **Static preload window, bottom-out stiffening, foot-slip ('walking') & tipping margins (`compute_foot_preload_state`, `compute_mount_stability_margins`)**:
  Evaluates per-foot static load against PrintDB load windows (e.g., Sorbothane 50D 1.5" hemisphere `31.1–62.3 N/foot`), applying hyperelastic bottom-out stiffening & reduced hysteresis when overloaded plus modest under-base thermal softening on Sorbothane; checks impulse-limited peak lateral shear vs static friction (`slip_safety_factor` / `walking_risk`), HULA ±2.5 mm lateral glide stroke, and dynamic overturning moment vs restoring gravity moment (`tipping_safety_factor` / `tipping_risk`).

Limits: no controlled same-machine ADXL frequency+damping A/B sweep across feet types exists yet
(tracked as an open protocol in `docs/PHYSICAL_MEASUREMENT_CAMPAIGN.md`); asymmetric corner-load
distribution from off-center CG is not yet split across individual feet.

## 2. Frame ballast

`frame.ballast_mass_kg` and `frame.ballast_location` (`base`, `top`, `distributed`) lump dead
weight on the frame corner nodes. On `rigid_bolted`, base ballast sits on grounded nodes and is
inert, as weight bolted to the bench would be; top ballast lowers the racking modes. On compliant
mounts it lowers the rigid-body modes as `√(k/M)` and cuts recoil. On lines it raises tension
and leaves the pendulum frequency unchanged.

## 3. Suspended mount (`feet_type: suspended_lines`)

One line per foot, attached at the frame corner directly above it (top corners of a CoreXY cube
or delta towers; frames with no upright there hang by the base corners), anchored
`suspension_length_mm` overhead.

| Property | Model | Check |
| :--- | :--- | :--- |
| Axial stiffness per line | `EA / L` | bounce `(1/2π)√(n EA / (L M))` within 3% of FE |
| Lateral stiffness per line | `T / L`, `T = M g / n` (geometric) | sway `(1/2π)√(g/L)` within 1.5% of FE, mass-invariant |
| Rotational stiffness | 0 (a line carries no moment) | yaw = sway × (attach radius / yaw gyradius) |
| Safety | `break strength / T` vs the line's design factor | flagged in diagnostics |

Line catalog (`SUSPENSION_LINE_CATALOG`, working-load secant `EA`):

| Line | EA (N) | Break (N) | Basis |
| :--- | ---: | ---: | :--- |
| `paracord_550` | 4,000 | 2,447 | MIL-C-5040H Type III: ≥550 lbf at ≥30% elongation (≤8.2 kN secant at break); estimate at light load |
| `uhmwpe_braid_200lb` | 26,000 | 890 | Samson AmSteel-Blue elastic elongation 0.46/0.70/0.96% at 10/20/30% of break (EA ≈ 29× break); Hangprinter firmware uses 20–100 kN |
| `nylon_mono_100lb` | 1,700 | 445 | 20–30% elongation at break; estimate |
| `steel_cable_1_5mm` | 101,000 | 1,500 | S3i 7x7 stainless: 57.3 GPa on nominal area |
| `bungee_cord_6mm` | 85 | 534 | MIL-C-5651 Type I 1/4 in: 10–18 lbf at 75% elongation |

All mount modes of a suspended printer are reported under `mounting_dynamics`, never as the
structural fundamental. Not modelled: the gravity righting moment `M g h` of a centre of gravity
below the attachment plane (matters only for bungee-class lines), splayed lines, line creep, and
swing build-up during printing (only the resonant reversal length `v / (2 f_sway)` is reported).
No accelerometer data from a hung printer was found to calibrate against. Published tests
(Sanladerer 2022, Ender-3 on elastic tie-downs) found prints identical to stock feet.

## 4. Belt refinements

### 4.1 Hot-chamber tension rise

For a constrained belt, the cord's elastic strain at operating temperature equals its installed elastic strain plus the differential free expansion of the frame and cord. PrintSim evaluates both strains using the integrated force–extension law and solves for operating tension.

$$
\varepsilon(T_1,\Theta_1)-\varepsilon(T_0,\Theta_0)
= (\alpha_{frame}-\alpha_{cord})(\Theta_1-\Theta_0),
\qquad
\varepsilon(T,\Theta)=\int_0^T\frac{dF}{EA_{tan}(F,\Theta)}.
$$

The catalog static rigidity scales the cord law. The cord CTEs are 5.0, −2.0 and 11.5 ppm/K for glass, aramid and steel. The calculation assumes a uniform frame and cord temperature and a fixed belt path. The compatibility equation reaches zero tension on loss of preload. Downstream vibration calculations keep their 0.25 N numerical floor. Set `gantry.belt.pretension_set_temp_c` to the temperature of the known tension measurement. Omitting it treats the specified tension as the operating value. Tests independently integrate the tangent compliance and reverse the temperature change. The 6 mm fiberglass example reaches 15.13 N from 7.6 N when heated from 21 to 53 °C, compared with approximately 15.9 N inferred from a published Voron pluck observation. [Analytical check](../../tests/test_mounting_and_belt_refinements.py)

### 4.2 CoreXY A/B tension mismatch

With the motors holding, belt A stretches by `x + y` and belt B by `x − y`:

`K = [[k_A + k_B, k_A − k_B], [k_A − k_B, k_A + k_B]]`, `M = diag(m_x, m_y)`.

`gantry.belt.tension_mismatch_pct` sets `T_A,B = T (1 ± p/200)`. With a constant `EA` a tension
difference would not change stiffness; the loops differ because they sit at different points of
the low-tension toe. The coupling `κ = (k_A − k_B)/(k_A + k_B)`, scaled by the belt's share of
each axis' compliance, is solved as an exact 2-DOF problem. Each axis' graph gains the other
axis' resonance as a secondary peak, and `ModalResult.belt_dynamics` reports both tensions, pluck
frequencies, the coupling and the cross peaks. At tensions past the toe (≥4 N/mm of width) the
coupling is a few percent; near the Voron-recommended 110 Hz it is larger.

### 4.3 Static `EA` correction

The catalog's Gates static `EA` used the 2M / 3M unit-strain modulus (18,000 / 30,000 lb/in per
inch of width) at every width. Gates' own long-length belting table (Light Power & Precision
manual, Table 6, tension at 0.1% elongation) and the narrow-belt rule give lower values for the
widths printers use. `ea_static_n` now equals PrintDB `tensile_stiffness_n_per_strain`
(parity-tested). An independent source agrees: Mitsuboshi patent US12247639B2 measures 29.8 N/%
per mm of width (2.98 kN/mm) on E-glass 2.0–2.5 mm pitch belts, within 6% of the Gates 2M figure.

| Belt | Static `EA` before → after (kN) | Basis |
| :--- | :--- | :--- |
| 2GT 6 mm | 18.9 → 16.9 | Table 6 LL2MGT06, 3.8 lb |
| 2GT 9 mm | 28.35 → 25.5 | Table 6 LL2MGT09, 5.7 lb (25.4 kN) |
| 2GT 10 mm, GT3 2MGT 10 mm | 31.5 → 28.3 | 10/9 × the 9 mm value |
| 2GT 12 mm | 37.8 → 34.0 | 2M modulus × 0.90 narrow-belt factor |
| 2GT 15 mm | 47.25 (unchanged) | wider than 1/2 in: no factor |
| 2GT dual 9 mm | 56.7 → 51.0 | 2 × the 9 mm value |
| 3GT 9 / 12 / 15 mm | 47.25 / 63.0 / 78.75 → 39.6 / 56.5 / 73.4 | Table 6 LL3MGT09 (8.9 lb), midpoint, LL3MGT15 (16.5 lb) |

The dynamic stiffness as installed is `ea_static_n ×` one family ratio
(`GATES_FIBERGLASS_DYNAMIC_STIFFENING`; GT3 2MGT × 0.97). That ratio is set from controlled
measurements in section 5.2: **1.85**, replacing the earlier fitted 2.0 and 2.23.

### 4.4 First-principles belt micromechanics, 3D Tet10 pitch-cell FEA & nonlinear shaker dynamics (2026-11-27)

All four legacy empirical belt sub-models (`0.52 / 2.3` exponential crimp fit, `0.0015 / 0.0145 / 0.036` flexural rigidity constants, `5.5e4` + `0.22 / 2.2` tooth seating, and `modal.py`'s `1 - 0.42 u_pen^1.5` / `0.30 + 0.85 exp(-q0/1.4)` / `0.82 f_eff` shaker heuristics) have been replaced by first-principles continuum/analytical models (`fea/belt_micromechanics.py`, `fea/belt_nonlinear.py`):

| Subsystem | First-Principles Model | Calibrated Constants / Validation |
| :--- | :--- | :--- |
| **Cord crimp toe** (`belt_crimp_factor`) | Costello helical-cord radial compaction against fiber/matrix confinement: `EA_tan(T) = EA_inf / (1 + β_0 exp(-λ_comp T))`, saturating at `N_c E_f A_f cos³(α)` | 6 mm 2GT E-glass 135 tex: `12.1 kN` @ 0 N (`+3.7%` vs Wang 2018 `11.7 kN`) → `22.5 kN` @ 100 N (`-0.5%` vs Wang `22.6 kN`); `0.1%` secant matches Gates Table 6 `16.9 kN`. |
| **Tooth-mesh shear & seating** (`gerbert_tooth_mesh_stiffness_n_m`) | 3D Tet10 active-set unilateral pulley-groove seating FEA (`scripts/calibrate_belt_pitch_cell_fea.py`, `data/touchstones/belt_pitch_cell_fea.json`) + Gerbert discrete spring chain with wrap pressure ratio `20 / Z_pulley` & Ling et al. (2020) DMA filled-EPDM small-strain dynamic factor (`EPDM_DYNAMIC_TOOTH_MODULUS_FACTOR = 1.45` at 40–150 Hz; `1.0` for TPU) | Static Tet10: `2GT`: `k_t_full = 32,934 N/(m·mm)`, `s_0 = 0.76`, `q_s = 5.85 N/mm`; `3GT`: `41,378`, `0.32`, `1.50`; `AT3`: `108,743`, `0.05`, `2.40` (mesh convergence `≤ 2.1%`). Dynamic 2GT EPDM: `47,755 N/(m·mm)`. |
| **Composite bending `EI_b` & wrap transitions** (`belt_flexural_rigidity_nm2`, `belt_effective_ea_n`, `wrap_transition_compliance_m_per_n`) | Exact 3D Tet10 2×2 ABD static-condensation bending FEA partitioned into cord-dominated & thermally softening matrix fractions; each belt-pulley transition adds `EI^1.5 / (8 R_i² T^2.5)` at that pulley's cord-line radius `R_i` (section 4.5; replaced the 2026-11-27 `3/8` coefficient and single averaged `R_eff`) | `2GT`: `0.001917 N·m²/m` (`70.6%` cord / `29.4%` elastomer); `3GT` (`2.41 mm`): `0.01289`; `AT3` (`1.90 mm`): `0.006225` (proving thick `3GT > AT3 > 2GT` in bending). |
| **Elastomer DMA thermal retention & damping** (`BeltSpec.tooth_modulus_retention`; shaper and `mechatronics.py` belt damping both use `fea/modal_damping.py::belt_damping_breakdown`, §1.2 of `02_modal_adjoint_shaper.md`) | Ling et al. (2020) DMA on EPDM/CSM timing-belt compound (`tan δ ≈ 0.06–0.08` → `ζ ≈ 0.03–0.04` base; `E'` drops `44%` from `25 → 120 °C`) | EPDM rated plateau `≤ 80 °C` (`1.0`), linear DMA decline to `0.56` at `120 °C` (floor `0.55`); TPU softens `> 45 °C` (`0.72` @ 65 °C, floor `0.35`). |
| **Coupled nonlinear shaker dynamics** (`solve_nonlinear_belt_shaker_response` in `modal.py`, updated 2026-12-05) | Vectorized harmonic-balance / describing-function solver (`~2–3 ms/axis`, Pyodide-WASM safe) on 2-DOF `[m_rot, m_car]` + unilateral tension-only Costello `EA(T)` branches + Beikmann–Perkins–Ulsoy (1996) 1:1 sag/runout & 2:1 parametric Mathieu–Duffing transverse whip + opt-in open-loop stepper sinusoidal magnetic spring $T = -h\sin(N_r\theta)$ (`NonlinearBeltDriveSpec.motor_elec_rad_length_m`, default `0.0` in `modal.py` to preserve tangent `k_motor_raw` per Jolliffe/CloakedWayne linear current sweeps; pure-NumPy describing function $2 J_1(\Phi)/\Phi$ with $C^1$-smooth pull-out saturation at $\Phi^* = 1.8412\text{ rad}$, inverted monotonically from exact 2-DOF air-gap load force $|F_{\text{mot}}(\omega, A)|$). `_solve_hb_curve` detects genuine multi-valued fold overhangs (`has_overhang`, `overhang_span_hz`) so `zeta_backbone` only engages on real jump-phenomenon overhang or slack (`slack_duty_peak > 0.02`), eliminating phantom broadening on smooth Costello softening; `NonlinearBeltDriveSpec.zeta_series_eff` supplies the compliance-weighted `(belt, bracket, frame)` series damping. | Cross-validated against full time-domain swept-sine ODE (`simulate_swept_sine_time_domain`; smooth Costello softening within 6%, opt-in sinusoidal stepper softening within 0.3–3% frequency & 0.0002–0.003 damping across 50–160 mm/s²/Hz at Klipper 1 Hz/s sweep rate, matching PrintDB `references/dynamics/stepper-electromagnetic-spring-midband-resonance` `-3.83%` @ 45° / `-15.05%` @ 90°). Eliminates double-damping by feeding pure DMA viscoelastic `zeta_belt_mat` + `zeta_series_eff` into the nonlinear solver and mapping intermittent slack duty cycle `D > 0.28` onto the exact unloaded-branch frequency `f_slack`. |

**Calibrated empirical benchmark summary (`printsim shaper-benchmark`, baselines refreshed):**
- **37 CoreXY machines (65 axes):** Overall MAPE improved **`9.88% → 9.73%`** (`-0.15%`; X `10.00%`, Y `9.50%`; `≤10%`: `39/65`, `≤15%`: `48/65`, `≤20%`: `58/65`).
- **All 40 machines (71 axes):** Overall MAPE improved **`10.69% → 10.61%`** (`-0.08%`).
- **17 controlled same-machine A/B sweeps:** **`17/17` direction match**, Ratio MAPE improved **`3.95% → 3.65%`** (`-0.30%`):
  - `jeff.k` Trident hot/cold sweep (historical 6.2 and 9.8 N model inputs): X **`+0.8%`** err (`1.141×` vs `1.132×`, was `+6.1%`), Y `-6.1%` err (`1.132×` vs `1.206×`).
  - CloakedWayne Monolith AWD `1.0 → 2.8 A` current sweep: **`+0.7%`** err (`1.178×` vs `1.170×`).
  - CloakedWayne `10 mm` GT3 vs GT2 EPDM swap: **`-1.1%`** err (`0.961×` vs `0.972×`); Aramid vs Fiberglass `+3.6%`.
  - LH 3-point tension sweep (`13.3 → 19.2 → 25.0 N`; measured `66.4 → 67.6 → 68.2 Hz` MZV): reproduces strictly concave diminishing frequency rise (`+4.5%` then `+2.2%`) and PSD sharpening.
  - CloakedWayne `12 mm` GT3 `89 → 200 N` (`+4.0% ZV / +5.75% MZV`): pure 2GT fiberglass Costello crimp is already `>99.9%` saturated at `89 N / 12 mm = 7.4 N/mm` (`+0.8%` on standard 2GT), confirming that the larger measured `89 → 200 N` jump on GT3 reflects GT3's softer compound (`e_seat = 0.90` at 89 N) seating further toward GT2 EPDM plus idler-bearing preload at extreme tension.

### 4.5 Pulley-wrap bending transitions (2026-11-29)

A belt with flexural rigidity `EI` under tension `T` cannot take a pulley's curvature step at the
string tangent point. It leaves the pulley `λ = √(EI/T)` early and joins the straight span through a
boundary layer of that length (Kong & Parker 2005 show, for the same Euler–Bernoulli belt, that
bending stiffness moves the departure points). Linearised on a frictionless pulley of cord-line
radius `R`, with curvature continuous at lift-off, the belt path exceeds the string path by
`λ³ / (12 R²)`. That excess shrinks as the tension rises, so a tension rise lets the span lengthen,
and each transition adds an axial compliance

  `c = EI^1.5 / (8 R² T^2.5)`  (`wrap_transition_compliance_m_per_n`).

`tests/test_belt_wrap_transition.py` checks it against an independent solve: the free span is solved
exactly for any lift-off point, and the lift-off point is found by minimising the potential energy
under the non-penetration constraint (agreement within 0.3 % on the excess, 1 % on its
T-derivative; PrintDB `references/dynamics/belt-pulley-wrap-bending-transition-compliance`). The term is valid for `λ ≪ R`, i.e. `T ≫ EI/R²` (≈ 0.3 N for 6 mm 2GT on a 20T
pulley). Below that a numerical floor `T + 0.85 EI/R²` keeps it finite; that floor has no source,
and it lowers the term by about 6 % at 9 N and 1 % at 40 N.

What changed from the 2026-11-27 version (audit B-23):
- **Coefficient `3/8` → `1/8`.** `3/8` is the free-span integral `λ³/(4R²)` with the string's own
  arc over the lift-off length not subtracted.
- **No transition at the carriage clamp.** The clamp holds the belt straight. A CoreXY branch now
  counts two transitions per idler it wraps (≥ 15°) and one onto the drive pulley. The delta long
  strand has three (top idler and motor); the delta short strand and the bedslinger strands have one each.
- **Each pulley's own cord-line radius.** The drive pulley and the XY-joint and corner idlers carry
  the cords on the pitch radius (toothed). The rear guide and S-wrap idlers press on the belt's back,
  so the cords run on the smooth idler radius plus the back-to-cord distance
  `h − h_tooth − PLD` (0.376 mm for 2GT, Gates PLD 0.254 mm). Before, one averaged
  `R_eff = max(½(R_p + R_back + h), R_p + 0.75 h)` was used for all transitions.

Not resolved per kit: whether a given XY-joint or corner idler is toothed or a smooth bearing stack,
and which face of the belt touches it. On the cord-construction belt model the bracket is narrow:
every transition at the pitch radius gives −6.5 % signed below 15 N, teeth riding on 13 mm F695
stacks at every idler −5.9 %, and the chosen rule −6.4 %.

Effect on the 43-machine shaper benchmark (held out, nothing fitted, ×1.85 belt factor unchanged):
- **MAPE** 8.72 → 8.42 %.
- **Signed error by operating tension:** below 15 N −4.9 → −0.4 %, 15–50 N +1.2 → +1.7 %,
  ≥ 50 N +2.2 → +2.3 %. Sweep directions 19/19 before and after.
- **The ×1.85 factor barely depends on the term.** It was fitted to the Monolith testbed at 89 N,
  where this term is under 0.5 % of belt compliance.
- **The slack-belt under-prediction mostly came from the old coefficient.**
- **Historical jeff.k Trident inputs of 6.2 and 9.8 N fit worse:** 1.144 / 1.150 → 1.077 / 1.087, against 1.132 / 1.206
  measured. The old `3/8` coefficient was what made the model's tension sensitivity at 6–10 N match
  that pair. The Y ratio now sits under its test floor of 1.08, and the uncited Monolith tension-drop
  targets (12 / 40 Hz) are missed (11.3 / 37.2 Hz; 11.35 / 34.6 Hz since the 2026-11-30 damping
  calibration). Both are recorded expected failures; see audit B-23.

**Still unmeasured: the belt's `EI`.** The term scales as `EI^1.5`, and no published `EI` for a GT2
or similar timing belt was found. 71 % of the Tet10 value comes from cord bending through an assumed
inter-filament bond: the elastomer alone gives 0.29× and fully bonded cords about 13×. A 30 mm
cantilever of 6 mm GT2 under 1–5 g, or the pluck frequency of a 50 mm span at 1–5 N against string
theory, would fix the term without a fit.

### 4.6 Time-domain belt drive simulation (2026-11-30)

`printsim belt-sim spec.yaml --scenario corner|line|shaker|gcode` (also `POST /api/belt-sim`, MCP `belt_sim`,
Studio belt-sim panel) follows every CoreXY belt along its real path while the machine makes a move. The rest of
PrintSim treats each branch (clamp to motor) as one spring. This model gives the tension in each span over time,
the flapping of each free span, and the nozzle error during and after the move. It runs every move twice: with
the full belt and with the lumped belt (one spring per branch, as everywhere else). Code: `fea/belt_drive_sim.py`,
`geometry/belt_path.py`, `gcode/trajectory.py`. An optional input shaper (`--shaper`, `--shaper-freq`) shapes the
commanded motion first, with the EI / 2HUMP_EI / 3HUMP_EI definition the machine's firmware builds
(`resolve_shaper_ei_defs`, as in `simulate_gcode`).

**Belt path.** `geometry/belt_path.py` turns the routing graph (§4.5, CAL-13) into circles:
- corner idlers that reverse the belt (deflection ≥ 175°) and drive pulleys sit on their station shafts;
- every other idler is the circle tangent to both of its graph segments, so the graph's tangent lines stay exact;
- radii are the cord-line radii.

Exact tangents and wraps are recomputed at every carriage position for both 2WD and AWD clamp-to-clamp loops (in AWD, each belt closes from its rear drive through the opposite rear corner idler `corner_rl_A` / `corner_rr_B` and outer Y return to its front drive, physically coupling front and rear motors without synthetic back-tension). On every example the clamp-to-clamp length of each 2WD and AWD loop is constant across the bed (to 1e-9 m on standard frames), as an ideal CoreXY requires. The rear S-wrap idlers are schematic points in the graph and overlap the motor pulley as circles, so they are left out. The stock drive wrap is then the plain tangent wrap (≈ 36–60°, not the real ~180°). That affects only the drawing and the tooth count in mesh, which still comes from the drive model at the spec wrap angle.

**Per-span modal & static FEA payloads.** `compute_corexy_belt_span_modal_data` and `compute_corexy_static_belt_span_tensions` (`fea/belt_drive_sim.py`, Pyodide-safe) evaluate every span's Euler-Bernoulli tensioned string-beam harmonics `f_n = (n / 2L) sqrt(T/mu + (pi n)^2 EI / (L^2 mu))`, first axial wave mode `(1 / 2L) sqrt(EA / mu)`, steady-state Galerkin standing-wave participation per structural mode (`ModalResult.belt_span_modes`, `ModeShape.span_modes`), and per-span static axial tension/strain/stress across `gravity`, `x`, `y`, and `xy` load cases including AWD rotor-coupled return-span transfer `dT_ret = (k_ret / (k_motor + 2 k_ret)) (dT_1 + dT_2)` (`StaticFEAResult.belt_span_tensions`).

**Stretch, per span.** A stretch wave runs at `√(EA/μ)` ≈ 1.9 km/s in 6 mm GT2, so the first axial mode of a printer
belt is near 0.6–1 kHz. Below it a span stretches evenly, so each span carries one tension.
- **Belt material.** Belt crosses a reference point fixed to each pulley's non-rotating frame at the pulley's surface
  speed. The unstretched belt in a span is `m = m0 + r_up φ_up − r_dn φ_dn`.
- **Stretch.** With `Λ(q)` the path length between reference points, the stretch is `δ = Λ(q) + ΔL_flap − m`.
- **Tension.** `δ = m ∫dT/EA(T) + c_ser T`, using the shared Costello `EA(T)` (`components.belt_tangent_ea_fn`).
- **Series compliance.** `c_ser` collects wrap transitions, idler shafts and bearings, tooth mesh and sag. It is set
  per branch so the branch has exactly the drive model's stiffness at pretension (`branch_k_by_id_n_m`), and shared
  among the branch's spans by their pulley contacts. The static carriage stiffness matches
  `k_belt_subsystem_n_m`: 92.2 vs 92.2 kN/m on `corexy_voron_style`.
- **Tension-only.** `T ≥ 0`.

**Flapping, per span.** Sine shapes `w = Σ q_m sin(mπx/l)` of the axially moving string with bending (Wickert &
Mote 1990):

  `q̈_m + (4v/l) Σ G_mn q̇_n + (2v̇/l) Σ G_mn q_n + ω_m² q_m = −(2/mπ)(a_0 + (−1)^(m+1) a_l)`,
  `ω_m² = (T/μ − v²)(mπ/l)² + (EI/μ)(mπ/l)⁴`, `G_mn = 2mn/(m² − n²)` for `m + n` odd.

- `v` is the belt speed through the span (mean of its two ends).
- `a_0` and `a_l` are the sideways accelerations of the span's ends. On CoreXY that is the X-runs carried in Y by
  the toolhead and gantry.
- The bowed span uses `ΔL = (π²/4l) Σ m² q_m²` more belt, which feeds back into its tension, as in
  Beikmann–Perkins–Ulsoy and §4.4's one-mode version.
- Shapes above 1.5 kHz are left out.
- Span length changes are treated as slow: shapes follow the current length. That is a first-order approximation at
  belt speeds far below the 50–70 m/s transverse wave speed.

**Moving parts.**
- **Carriage and gantry.** Carriage X (`x_moving_mass_kg`) and gantry Y (`y_moving_mass_kg`), with smoothed Coulomb
  rail friction (`axis_guideway_friction_n`).
- **Motors.** Each rotor sits on its magnetic spring to the commanded angle (`k_motor_axis_n_m` per motor), with
  Acarnley/Leenhouts damping (`stepper_em_damping_at_rpm`).
- **Idlers.** Each idler is a spinning ring whose inertia comes from its size (ASSUMED 4000 kg/m³, 5 mm bore: ~4 g,
  9e-8 kg·m² for 20T), with an ASSUMED 0.2 N·mm bearing drag.
- **Belt mass.** Half of each span's belt mass moves with each end.
- **Damping and frame.** Belt material damping is Kelvin–Voigt at the axis drive frequency, from
  `belt_damping_breakdown`. Flap damping uses the same `max(0.025, 0.75 ζ_belt)` as §4.4. The frame is rigid.
- **Motor commands** come from the belt geometry at the commanded position. They are the belt each motor must feed to
  keep its side's stretch, which reduces to Klipper's `A = X + Y`, `B = X − Y` on an ideal layout.
- **Integration** is fixed-step RK4 at `0.5/ω_max`. A 40 mm corner on `corexy_voron_style` takes ~2.5–5 s with all
  14 spans flapping (98 shapes).

**Checks** (`tests/test_belt_drive_sim.py`):
- string modes match `(n/2l)√(T/μ)√(1 + (EI/T)(nπ/l)²)` within 0.5%;
- the moving-string fundamental matches Wickert–Mote `(1/2l) c (1 − v²/c²)` at `v = 0.5c` within 1%. At real speeds
  the shift is under 0.2%;
- static carriage stiffness equals the drive model within 1%, full and lumped, 2WD and AWD;
- with motors locked, free vibration is at `√(k/m)/2π` within 0.5%, with amplitude kept to 0.2% over 0.3 s;
- with motors free, the frequency matches the exact 2-DOF drive (`_solve_coupled_drive_2dof`) within 1%;
- a seeded span rings at its string frequency within 2%;
- an independent geometrically nonlinear Exudyn ANCF cable gives the same first flapping frequency within 0.11%
  at 9 and 40 N on 182 and 390 mm spans. Each span is pinned, pulled by the tension and kicked at mid-span. This is
  `scripts/crosscheck_belt_sim_exudyn.py`, which needs `exudyn`, installed on its own;
  `tests/test_belt_drive_sim_exudyn.py` skips without it;
- a machine at rest stays at rest under pretension;
- a 1 N belt in a 20 m/s² corner goes slack but never pushes;
- 20 mm X and Y moves turn both motors by `20 mm / r`, with the CoreXY sign pattern;
- a heavier toolhead rings more.

**What it shows on `corexy_voron_style` (9 N, 8 m/s² corner):**
- span tension swings 3.2–16 N;
- the four X-run clamp spans flap up to 0.13–0.29 mm and ring at 75–100 Hz, against 90 Hz at rest;
- peak nozzle error is 239 µm with the full belt vs 225 µm lumped, and ringing RMS after the move is 25 vs 33 µm.

**What it cannot fix without measurements.** The model reuses the belt constants of §4.4–4.5, so the open items of
§4.7 carry over unchanged:
- the fitted ×1.85 dynamic stretch factor;
- the unmeasured GT2 `EI`;
- the real tension on a given machine.

These dominate today's shaper-frequency error. Three bench tests would settle them, and the results go to PrintDB:
1. **Stretch stiffness while vibrating.** Hang 1–3 kg on about 200 mm of belt, tap it, and read the ring with an ADXL
   (~40–50 Hz at 2 kg for 6 mm GT2). Repeat for several masses to get `EA(f, T)`.
2. **Bending stiffness.** Droop of a 30 mm cantilever under a 1–5 g tip load.
3. **Pluck.** Pluck frequency of a known span under a hanging weight. This checks `μ` and `EI` at low tension.

A high-speed-camera or laser-triangulation measurement of one span's flapping during a corner would validate the
per-span flapping directly.

**Not modelled (v1):**
- frame and toolhead modes (rigid frame);
- out-of-plane flapping;
- tooth skipping or ratcheting;
- belt slip on smooth idlers;
- pulley eccentricity;
- detent and microstep torque ripple;
- bedslinger and delta belts.

Custom pulley layouts are the next step, built on `belt_path.py`.

### 4.7 Still open

| Item | Finding |
| :--- | :--- |
| Dynamic ratio `1.85` | Controlled testbeds support `1.6–2.0×` over Gates Table 6 static `EA`; no published 40–150 Hz dynamic `EA(f, T_0)` bench curve for glass-cord timing belts yet |
| Linear mass | Gates sonic-meter constant `1.4 g/m` per mm → `8.4 g/m` (6 mm), `12.6 g/m` (9 mm); catalog agrees (`8.3 / 12.45 g/m`) |
| 3GT / AT3 real CoreXY ADXL data | 3D Tet10 pitch-cell FEA & Costello cord models now anchor `k_t`, `EI_b`, and crimp, but zero real CoreXY ADXL sweeps exist for 3GT or AT3 |

### 4.8 Monolithic 301 stainless-steel band drives (2026-12-05)

`BELT_CATALOG` includes two Belt Technologies 301 Full-Hard stainless-steel strip drives (`steel_band_10mm`: 10 × 0.051 mm, $EA = 98.43\text{ kN}$, $\mu = 4.03\text{ g/m}$, $T_{\max} = 100\text{ N}$, $D_{\min} = 25.5\text{ mm}$; `steel_band_12mm`: 12 × 0.076 mm, $EA = 176.0\text{ kN}$, $\mu = 7.20\text{ g/m}$, $T_{\max} = 180\text{ N}$, $D_{\min} = 38.0\text{ mm}$), using `body_material="steel_band"`:

- **Linear Hookean axial stiffness & zero crimp:** `belt_crimp_factor` returns `1.0` and `belt_tangent_ea_fn` returns constant $EA = E w t$ ($E = 193\text{ GPa}$) with no elastomer thermal softening (`tooth_modulus_retention = 1.0`).
- **Strip flexural rigidity & neutral axis:** $EI = E w t^3 / 12$ (`belt_flexural_rigidity_nm2`) and half-thickness neutral-axis offset $t/2 \approx 0.03\text{ mm}$ (`belt_back_to_cord_m`).
- **Rigid capstan coupling & low steel damping:** `gerbert_tooth_mesh_stiffness_n_m` returns $10^9\text{ N/m}$ (eliminating rubber tooth shear compliance) and `LOSS_FACTOR_TABLE["belt_cord_steel_band"] = 0.012` (`LOSS_FACTOR_TABLE["belt_elastomer_steel_band"] = 0.002`) reflects low intrinsic steel hysteresis.
- **Fatigue-life pulley diameter gate ($D/t \ge 500$):** `_installed_belt()` flags any steel-band pulley with pitch diameter below `min_back_idler_diameter_mm` ($D_{\min} = 500 t$) as a bend-fatigue violation (`pulley_teeth` supports up to `80` so 42T–60T crowned capstan drums clear the gate).

### 4.9 Capstan wire-rope, braided-fiber & two-stage reducer drives (2026-12-05)

`src/printsim/fea/capstan.py` extends `BELT_CATALOG` and `GantrySpec.capstan` (`CapstanDriveSpec`) with 8 PrintDB-hydrated capstan cables (`capstan_ss_7x19_{0_8,1_2}mm`, `capstan_tungsten_{0_6,0_9,1_2}mm`, `capstan_dyneema_{sk99_1_0,dm20_1_2}mm`, `capstan_vectran_1_0mm`) and a gearless two-stage capstan speed reducer usable on any belt or cable drive:

- **Effective pitch radius & two-stage reduction:** $D_{\text{eff}} = D_{\text{drum}} + d_{\text{cable}}$; with `reducer_enabled=True`, $N_{\text{red}} = (D_2 + d_1) / (D_1 + d_1)$ and motor-referred pitch radius $R_{\text{eff,motor}} = R_{\text{drive}} / N_{\text{red}}$, propagating identically across `kinematics/solvers.py`, `fea/modal.py`, `fea/mechatronics.py`, `fea/belt_drive_sim.py`, and `PathDriveModel`.
- **Werkmeister & Slocum (2007) wrap-arc compliance:** Replaces rubber Gerbert tooth shear on wrapped cables and friction-wrapped bands with exponential-decay wrap compliance $C_{\text{wrap}} = \frac{R_{\text{eff}}}{\mu_{\text{eff}}\,EA}(1 - e^{-\mu_{\text{eff}}\theta})$, reverting to $R_{\text{eff}}\theta/EA$ as $\mu_{\text{eff}}\to 0$ and keeping pinned/clamped steel bands rigid ($10^9\text{ N/m}$).
- **Euler–Eytelwein traction & clamp relief:** Friction-wrapped drums enforce $F_{\text{slip}} = 2 T_0 \tanh(\mu_{\text{eff}}\theta/2)$ (with $1/\sin 30^\circ = 2\times$ wedge amplification for `v_groove`), while clamped/pinned drums report residual anchor load $T_{\text{peak}} e^{-\mu_{\text{eff}}\theta}$.
- **Costello wire-rope mechanics, Drucker–Tachau bending fatigue & thermal CTE:** Individual-wire $EI = n_w \frac{\pi}{64} d_w^4 E_w \cos\alpha$, outer-wire bending stress $\sigma_b = E_w d_w / D$ ($d_w = d/15$ for 7×19, $d/25$ for 7×49), Sava $D/d$ fatigue gates ($25\times$ for 7×19, $18\times$ for 7×49, $10\times$ for braids), and cord CTEs (`tungsten: +4.5`, `304 SS: +16.5`, `UHMWPE: -12.0`, `Vectran: -4.8` ppm/K) plus UHMWPE thermal creep checks.
- **Helical drum fleet angle & two-stage reducer series stiffness:** Active axial travel $\Delta z = (S / (\pi D_{\text{eff}})) p_g$ yields $\alpha_{\text{fleet}} = \arctan((\Delta z/2)/L_{\text{lead}})$ (flagged above `2.0°` grooved / `1.5°` smooth unless `translating_drum=True`), hollow-drum inertia $J_{\text{drum}}$, Townsend–Salisbury (1988) bending/bearing efficiency $\eta_{\text{cap}}$, and stage-1 series linear stiffness $k_{\text{reducer,lin}} = n_c R_{2,\text{eff}}^2 / (R_{\text{drive}}^2 (L_1/EA_1 + C_{w1} + C_{w2}))$ with zero reversal backlash and zero belt-tooth chordal VFA.

## 5. Identifying belt stiffness from what an owner can measure

The catalog's dynamic `EA` is a fitted number. It cannot be read from a datasheet: Gates quotes
one low-load point (tension at 0.1% elongation, 16.9 N on a 6 mm belt), and the published pull
tests sample too coarsely to resolve the 5–90 N range printers run in. The belt's stiffness as
installed has to be measured, and three things an owner can already measure are enough.

**Tension from the plucked span** is exact string physics, with a bending correction for short
spans:

`f = (1 / 2L) √(T / μ) √(1 + π² EI / (T L²))`, so `T = 4 μ L² f² − π² EI / L²`.

Check: the Monolith matched-tension shootout set four 10 mm belts to about 89 N. Their different
masses (12.36, 14.99, 13.99, 12.88 g/m) predict 282.9, 256.8, 265.9 and 277.1 Hz on a 150 mm
span; measured 283, 257, 266 and 277 Hz.

**Stiffness from the axis resonance.** One axis is a chain of springs under the moving mass:

`1 / (m (2π f)²) = C₀ + G / EA`

`G = 1 / Σ(1 / Lᵢ)` is the belt-path geometry factor over the parallel branches between carriage
and motor pulleys. It is fixed by frame size and toolhead position, and it is the only term that
moves with position; `EA` is the only term that moves when the belt is swapped or re-tensioned.
`C₀` is everything else in series (tooth mesh, motor, mounts, frame, toolhead).

| Experiment | What varies | What it returns |
| :--- | :--- | :--- |
| Position sweep: same axis at 3+ toolhead positions | `G` | `EA` and `C₀` by a straight-line fit |
| Belt swap: two belts of known stiffness ratio `ρ` | `EA` | belt share `s = (1 − (f_A/f_B)²) / (1 − 1/ρ)` |
| Tension sweep: same belt at two pluck frequencies | `EA(T)` | `EA_hi / EA_lo = 1 + ((f_hi/f_lo)² − 1) / s` |

`printsim belt-identify <spec> --axis X` prints where to measure and what the model predicts;
adding `--point u,v,freq_hz` for each position returns the in-place `EA`, the belt share and the
fit quality. Code: `fea/belt_identification.py`.

Belt geometry in the forward model follows the toolhead position (it used centre-of-bed
geometry everywhere). With the perimeter routing of section 5.2 a 2WD machine's geometry factor
changes little across the bed, so the position sweep is informative mainly on AWD machines,
where the toolhead gets close to a motor; on 2WD a belt swap or an AWD comparison separates the
belt better.

What the available observations say when put through these relations:

| Observation | Result |
| :--- | :--- |
| One machine, 6 mm → 12 mm belt: 40.9 → 47.2 Hz | Belt carries 50% of the axis compliance at 6 mm |
| One machine, pluck 80 → 120 Hz: shaper 32 → 34 Hz | `EA` rises 20–37% for 2.25× tension (`EA ∝ T^0.2–0.4`), for a belt share of 0.35–0.65 |
| Gates break strength / `EA` (556 N / 16.9 kN, 845 N / 25.4 kN) | 3.3% strain if linear to break, the failure strain of glass filament: the datasheet figure is close to the elastic stiffness of the glass itself |
The break-strength row bounds the answer from above: a cord cannot be much stiffer than its own
glass. Glass-cord datasheets (NGF) give a 135 tex cord a break load of 78–88 N at 2.6%
elongation, about 3.0–3.4 kN per cord, so the elastic stiffness of the glass in a belt is
`break strength / 2.6%`: 21–24 kN for a 6 mm 2GT at its minimum rated strength, more at typical
strength. An installed stiffness of 1.6–2.0× the low-load datasheet point is consistent with that.

### 5.1 Cross-machine data cannot settle it

`scripts/belt_split_study.py fit` sweeps belt stiffness and mount stiffness against five
community machines with documented shaper results. The error is nearly flat across belt values
because per-machine errors of 10–25% (opposite sign on X and Y, different on each machine) swamp
the difference; one Trident with raw accelerometer files in the project measures 50.3 / 36.1 Hz
against a preset of 67 / 47 Hz. Only a controlled change on one machine separates the belt from
the rest.

### 5.2 Controlled same-machine measurements (Monolith 300 mm testbed)

CloakedWayne's testbed (Monolith Discord `#updates`; 300 mm, 4040 / 2040 frame, Carbonara beam,
10 mm Gates EPDM belts at about 89 N, LDO 42STH48-2504AH at 36 V, Beacon accelerometer, room
temperature) was measured with one thing changed at a time. ZV frequencies read from the posted
Klipper graphs:

| Experiment | Measured | Model before | Model now |
| :--- | :--- | :--- | :--- |
| AWD, 2.5 A (2025-07-10) | X 178.6, Y 114.4 Hz | 168.6, 119.0 | 162.9, 113.2 |
| 2WD, same machine and day | X 129.0, Y 83.2 Hz | 139.3, 95.8 | 125.0, 83.8 |
| AWD / 2WD frequency ratio | 1.384, 1.375 | 1.210, 1.242 | 1.30, 1.35 |
| Current sweep, AWD Y at 1 / 1.5 / 2 / 2.5 / 2.8 A (2025-08-12) | 97.4 / 104.0 / 107.6 / 110.4 / 111.6 Hz | 100.4 / 110.1 / 115.8 / 119.0 / 120.2 | 97.8 / 106.0 / 110.6 / 113.2 / 114.2 |
| All nine points, rms error | | 5.9% | 3.5% |

Two results follow.

**Belt routing.** Going from AWD to 2WD multiplies the non-motor compliance by 1.9–2.0 on both
axes. The earlier 2WD model had one short branch straight from the gantry to the motor and one
long return branch, `EA (1 / 0.5P + 1 / 1.5P) = 2.67 EA / P` at bed centre, only 1.5× softer than
AWD. In the real perimeter routing (Voron, Monolith, classic CoreXY) neither branch runs straight
to the motor: one goes forward to the front idler and back along the side, the other to the far
rear idler and across the rear. Both are about `P` long at centre, giving `2 EA / P`, exactly
half the AWD value of `4 EA / P`. The branch lengths in `compute_drive_stiffness_details_n_per_m`
now follow that routing. Consequences: both layouts are softest at bed centre; a 2WD machine
changes little front to back; an AWD machine changes more, because the toolhead gets closer to a
motor. The developer of that testbed describes the same behaviour independently.

**Motor and belt shares.** In the current sweep `1 / f²` is linear in `1 / I` to within 0.6%, the
signature of a magnetic spring in series, and its slope puts the motor at 19% of the Y-axis
compliance at 2.5 A. With the routing fixed, the one remaining free number is the belt's dynamic
stiffness. Values from 1.6 to 2.0 times the datasheet figure reproduce all nine measurements
about equally well (3.3–3.8% rms depending on whether motor stiffness is taken at standstill);
**1.85** is used. For the 10 mm belt at 89 N that is 52 kN as installed against 28.3 kN on the
datasheet, and 63 kN in the earlier model.

Remaining gap: the modelled AWD / 2WD ratio is still 3–6% under the measurement.

### 5.3 Historical stock Voron check

The stock Voron presets looked unbalanced against the curated touchstone rows (X high, Y low).
That was not a model error. Those rows are typical values rather than measurements, with X / Y
ratios of 1.14–1.21 that a stock Voron's moving-mass ratio (about 2.1) cannot produce, and the
presets ran 28 N of belt tension where Voron documents a 110 Hz pluck (9–10 N). Against
the historical Trident comparison below used a gauge-to-force conversion corrected on December 4. The owner reported dial readings of 1.4 cold and 2.2 hot. [Corrected calibration and replay](../BELT_AND_MOTOR_STIFFNESS_REVIEW_2026-12-04.md)

| Measurement | Measured | Model, lumped bracket estimate | Model, CAD kit brackets (current tree) |
| :--- | :--- | :--- | :--- |
| Trident 300 hot, dial 2.2, modeled here at 9.8 N | X 61.4–64.0, Y 40.8–42.2 Hz | 58.1, 41.1 | 64.3, 45.3 |
| Same machine cold, dial 1.4, modeled here at 6.2 N | X 55.4, Y 34.4 Hz | 49.6, 37.0 | 54.5, 41.1 |
| Trident R2 + Tap, peaks, 110 Hz pluck assumed | X 50.3, Y 36.1 Hz | 52.6, 37.4 | 57.5, 41.0 |

X / Y is 1.39–1.61 measured and 1.34–1.42 modelled. The change from cold dial 1.4 to hot dial 2.2 raised that
machine 11–23%; the model gives 10–18%. The gantry-bracket model changed while this was being
checked (a lumped printed-bracket estimate of about 3.4 µm/N was replaced by CAD kit brackets
at about 0.5 µm/N); the stiffer brackets fit X slightly better and Y worse, and the Tap machine
reads about 14% high with them.

**Preset change (2026-11-26).** The four stock Voron presets (`voron_trident_300`,
`corexy_voron_style`, `ldo_voron_trident_revd_300`, `ldo_voron_24_revd_300`) now ship
`pretension_n: 9.0`, which is a 110 Hz pluck on a 150 mm span with the catalog belt mass.

| Preset | X / Y effective (Hz) | X / Y MZV (Hz) | Recommended accel (mm/s²) |
| :--- | :--- | :--- | :--- |
| `voron_trident_300` | 60.6 / 42.6 | 62.8 / 44.2 | 7100 |
| `corexy_voron_style` | 59.1 / 41.6 | 61.7 / 43.2 | 6800 |
| `ldo_voron_trident_revd_300` | 63.7 / 44.0 | 66.3 / 45.3 | 7600 |
| `ldo_voron_24_revd_300` | 62.4 / 43.1 | 64.6 / 45.3 | 7200 |
| `corexy_flying_gantry_300` (generic starter) | 57.7 / 39.9 | 60.2 / 41.4 | 6400 |
| `corexy_fixed_gantry_300` (generic starter, Studio default) | 59.1 / 40.7 | 61.6 / 42.4 | 5300 |

The measured Trident (PF Makes dial 2.2, hot) is MZV 61.4–64.0 / 40.8–42.2 Hz. The two generic 6 mm 2WD
starters were at 28 N as well (X 63.9 / Y 44.3 and X 65.8 / Y 45.4 Hz, 6700 mm/s² each) and
take the same 9.0 N. The tuned builds keep their own tensions.

**Literature check (2026-11-26).** No published work identifies GT2 belt stiffness in place on a
printer or stage and reports it against the datasheet, and no measured dynamic-to-static ratio
exists for a glass- or aramid-cord timing belt. What the search did establish:

| Chain element | Independent source | Model (Trident, X axis) |
| :--- | :--- | :--- |
| Stepper magnetic spring | Jones: `k = N_r T_hold (I / I_rated)` = 16.0 N·m/rad at standstill | 14.5 N·m/rad per motor |
| Tooth mesh | Koyama 1979: 17–29 N/mm per tooth per mm width (L-section), scaled to 2.1–3.4 kN/mm | 4.0 kN/mm, 6% of cord compliance |
| Belt cord | controlled testbed data: 1.6–2.0× datasheet (section 5.2) | 1.85× datasheet at working tension |
| Mounts and brackets | none | 3.4 µm/N lumped estimate |

Motor and tooth mesh agree with independent figures. Synthetic-fibre ropes show dynamic
stiffness of 2–3× static that rises with mean load and falls with amplitude (ABS mooring
guidance); that comes from the polymer's amorphous phase, which glass lacks, so it is an analogy
only. The belt's dynamic ratio therefore rests on the controlled measurements in section 5.2.

## 5.4 Static Gantry Parallelogram Skew, Opt-In Time-Domain Yaw & Verification Extensions (2026-12-05)

1. **Static Parallelogram Skew (`fea/gantry_racking.py` → `compute_static_gantry_skew`)**:
   Under unequal CoreXY belt tensions $T_A \neq T_B$ (mismatch percentage $p$, $\Delta T = T_A - T_B = T_0\,p/100$), opposing diagonal belt spans exert a net static racking couple $\tau = -W_g\,\Delta T$ across the XY-joint separation $W_g = x_r - x_l$. Against the series mechanical yaw stiffness $k_{\theta,\text{mech}} = (1/k_{\text{car,yaw}} + c_{\text{struct}})^{-1}$ (from Y-carriage yaw stiffness and FE-condensed beam/XY-joint compliance), the gantry settles to skew angle $\theta_{z,0} = \tau / k_{\theta,\text{mech}}$, yielding printed square diagonal discrepancy $e_{\text{diag}} = \sqrt{2}\,L_{\text{sq}}\,|\sqrt{1+\sin|\theta_{z,0}|}-\sqrt{1-\sin|\theta_{z,0}|}| \approx \sqrt{2}\,L_{\text{sq}}\,|\theta_{z,0}|$.
2. **Opt-In Beam-Yaw DOF in Time-Domain Belt Simulator (`fea/belt_drive_sim.py` → `BeltSimOptions(enable_yaw=True)`)**:
   Adds the gantry yaw coordinate $\theta_z$ coupled to the exact geometric per-span yaw lever $j_{\theta,s} = \partial\Lambda_s/\partial\theta_z$, off-center toolhead inertia $m_{\text{th}} d(x)$ with exact energy-conserving Coriolis/centrifugal terms, $k_{\theta,\text{mech}} / c_{\theta,\text{mech}}$, and A/B pretension split, recording `yaw_rad` and `yaw_peak_mrad` / `yaw_steady_mrad` / `predicted_100mm_diag_skew_mm` in `BeltDriveSimResult.summary()`.
3. **Broadband Spectral FRAC, Per-DOF MAF & Sparse Legendre PCE Sobol (`fea/adxl_calibration.py`, `engine/signoff.py`, `engine/pce_sensitivity.py`)**:
   - `compute_spectral_frac()` evaluates amplitude-spectrum FRAC over the active resonance band (`25–120 Hz`) plus peak-normalized band NRMSE on every `AxisCalibrationResult`.
   - `compute_shared_node_maf()` pairs shared-node MAC with per-DOF Modal Assurance Fit residuals (`maf_max_dof_residual`, `maf_worst_dof`, `maf_top_node_residuals`, satisfying $\|\mathbf{r}\|_2^2 = 1 - \text{MAC}$) inside `match_modes_across_levels()`.
   - `engine/pce_sensitivity.py` (`printsim signoff --pce-sensitivity`) fits a pure-NumPy Blatman–Sudret (2011) hyperbolic sparse Legendre PCE via OMP + analytical QR hat-matrix LOO cross-validation ($Q^2_{\text{LOO}}$) over variance-matched LHS draws (`scale = 1 + sqrt(3) * sigma_rel * u`) to extract closed-form first-order ($S_i$), total-effect ($S_{Ti}$), and pairwise interaction ($S_{ij}$) Sobol indices.

## 6. References

- Wickert, J. A. & Mote, C. D. (1990), "Classical Vibration Analysis of Axially Moving Continua," *ASME J. Appl. Mech.*, 57(3), 738–744 (moving-string natural frequencies).
- Kong, L. & Parker, R. G. (2004), "Coupled Belt-Pulley Vibration in Serpentine Drives With Belt Bending Stiffness," *ASME J. Appl. Mech.*, 71(1), 109–119.
- Ntarladima, K., Pieber, M. & Gerstmayr, J. (2023), "A model for contact and friction between beams under large deformation and sheaves," *Nonlinear Dynamics*, 111(22), 20643–20660 (the Exudyn belt-drive work behind `scripts/crosscheck_belt_sim_exudyn.py`).
- PrintDB `references/dynamics/axially-moving-belt-span-flapping` and `references/dynamics/ancf-belt-sheave-contact-crosscheck` (the §4.6 flapping model, its checks and the Exudyn cross-check).
- Barry Controls, isolator selection guide (damping ratios; coupled sway/rock modes).
- Mason UK AB104 (natural frequency from static deflection, dynamic/static ratio).
- Sorbothane data sheet 101 (tan δ and dynamic modulus by durometer).
- Structural Concepts, University of Manchester (pendulum on parallel and inclined lines).
- Samson Rope AmSteel-Blue; S3i wire rope technical data; MIL-C-5040H; MIL-C-5651.
- Gates Light Power & Precision Drive Design Manual, Table 6 (long-length belting); Gates/SDP "Belt Tensile Properties"; Gates Mectrol "Timing Belt Theory"; Gates sonic tension meter manual.
- Wang et al. 2018, Robotics 7(4):75 (GT2 belt nonlinear stiffness).
- L. Kong & R. G. Parker 2005, "Steady Mechanics of Belt-Pulley Systems", J. Appl. Mech. 72(1):25-34, doi:10.1115/1.1827251 (bending stiffness moves the belt departure points).
- Voron forum, "Belt tension vs temperature"; Voron secondary printer tuning guide.
- Klippain Shake&Tune belts-comparison documentation.
- CloakedWayne, Monolith Discord `#updates`: "LDO Gantry Kit in 2WD Config", "SLM MGN12H vs LDO kit MGN9H XY-joints", "Stepper Currents" input-shaper comparisons (2025).
- Mitsuboshi US12247639B2 (belt modulus by cord type); NGF Europe glass cord brochure.
- D. W. Jones, "Stepping Motor Physics" (University of Iowa); Koyama et al. 1979, Bull. JSME 22(169); ABS Guidance Notes on Fiber Rope for Offshore Mooring (2011).
- T. Sanladerer 2022, "Wobbly 3D printer makes for better parts"; CNC Kitchen paver noise test.

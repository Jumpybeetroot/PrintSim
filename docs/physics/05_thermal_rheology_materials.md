# 05 — Hotend Thermal, Melt Rheology & Material/Hardware Catalog Audit

**Scope:** `src/printsim/thermal/hotend.py`, `src/printsim/thermal/filaments.py`, `src/printsim/schema/materials.py`, `src/printsim/schema/profiles.py`, and the hardware catalogs in `src/printsim/schema/printer.py`.
**Method:** I read every line of the files above. I re-derived the models by hand and ran one numerical audit script, `uv run python …/scratch/audit_thermal.py`. That script checks every material, profile, stepper and belt variant, plus all six filaments through `simulate_hotend_thermal` on `examples/corexy_voron_style.yaml`. I compared the results with closed-form solutions and with vendor and handbook data. No `src/` or `tests/` file was changed.

---

## 1. Governing Equations, Dimensional Checks & Assumptions

### 1.1 Heatbreak conduction ([hotend.py:L179-183](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L179-L183))

$$A_{hb} = \pi\left(r_o^2 - r_i^2\right),\quad r_o = r_i + t_w,\qquad R_{hb} = \frac{L_{hb}}{k_{hb}A_{hb}}\;\left[\frac{\text{m}}{\text{W m}^{-1}\text{K}^{-1}\,\text{m}^2} = \text{K/W}\right]$$

Hand check on the default Ti-6Al-4V part (ID 2 mm, wall 0.25 mm, L 12 mm): $A = 1.767\ \text{mm}^2$ and $R = 1013.5\ \text{K/W}$. The code returns 1013.5 K/W. ✅

### 1.2 Cold-side energy balance ([hotend.py:L186-190](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L186-L190))

$$\dot Q_{hb} = \frac{T_h - T_\infty}{R_{hb}+R_{hs}},\qquad T_{cold} = T_\infty + \left(\dot Q_{hb} + \dot Q_{par}\right)R_{hs},\qquad \dot Q_{par} = 0.016\,(T_h - T_\infty)$$

This is a series resistance network with one cold node. Units are W and K. The parasitic term (radiation and convection from the block into the heatsink) is a lumped 0.016 W/K conductance with no citation. For the defaults it dominates the heat leak: $\dot Q_{par} \approx 3.0$ W against $\dot Q_{hb}\approx 0.19$ W. The creep criterion is $T_{cold} > T_g - 6\,^\circ\text{C}$.

### 1.3 1-D axial finite-volume profile ([hotend.py:L59-159](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L59-L159))

Steady fin equation, discretised on $n=40$ uniform nodes:

$$\frac{d}{dz}\!\left(kA\,\frac{dT}{dz}\right) - g_{amb}'(T - T_\infty) = 0
\;\Rightarrow\; \sum_{nb} G_{i,nb}(T_i - T_{nb}) + g_{amb,i}(T_i - T_\infty) = S_i,\qquad G_{i,i+1} = \frac{(kA)_{i+1/2}}{\Delta z}$$

The heater block is held at temperature by a penalty Dirichlet condition ($G_{pen}=10^4$ W/K). The heatsink is a uniform distribution of $1/R_{hs}$. The source term $S$ is radiative injection into the first two heatsink nodes. Units are W/K for every conductance. ✅

**Patankar (1980, §4.2.3)** states that the face conductance between two cells in series must be the *harmonic* mean, $(kA)_{i+1/2} = 2(kA)_i(kA)_{i+1}/[(kA)_i+(kA)_{i+1}]$. The code uses the arithmetic mean (see the findings table).

### 1.4 Transient heat-up ([hotend.py:L207-228](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L207-L228))

$$C\frac{dT}{dt} = P_{in}(t) - \left(\frac{1}{R_{hb}+R_{hs}} + h A_{blk}\right)(T - T_\infty),\qquad C = m_{blk}c_{blk} + m_{noz}c_{noz} + 2.5\ \text{J/K}$$

The integrator is explicit Euler with $\Delta t = 0.25$ s. For the default (Cu block, 14 g) $C\approx 9.8$ J/K and $G\approx 0.033$ W/K, so $\tau = C/G\approx 300$ s. The stability limit is $\Delta t < 2\tau$. ✅
PLA heats up in 27.8 s on a 70 W heater, which matches a lumped estimate of $C\,\Delta T/P\approx 26$ s. ✅ After reaching temperature the controller is P-only with an 8 K band, which leaves a steady offset of about $8\,P_{loss}/P_{max}\approx 0.8$ K.

### 1.5 Bed heat-up ([hotend.py:L230-243](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L230-L243))

$C_{bed}\dot T = P - h A (T - T_\infty)$, with $h = 14$ W m⁻² K⁻¹ (natural convection plus radiation from the top face only) and $C_{bed} = m_{plate}c_{plate}$.

### 1.6 Heater-power-limited flow ([hotend.py:L246-250](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L246-L250))

$$e_v = \rho\left[c_p (T_p - T_\infty) + L_f\right]\ [\text{J/mm}^3],\qquad Q_{pow} = \frac{0.88\,P_{htr} - \dot Q_{loss}}{e_v}$$

Units: $\text{kg/m}^3 \times 10^{-9}\ \text{m}^3/\text{mm}^3 \times \text{J/kg} = \text{J/mm}^3$. For PLA, $e_v = 0.48$ J/mm³, which matches the code comment. ✅

### 1.7 Melt-zone conduction limit (reference model vs. code)

**Physically based reference: Graetz/Lévêque plug-flow heating.** The governing energy balance for a heated bore at constant wall temperature $T_w$ is:

$$\rho c_p \bar u \frac{\pi D^2}{4}\frac{dT_m}{dz} = h\pi D (T_w - T_m),\quad Nu = \frac{hD}{k} = 3.66
\;\Rightarrow\; \theta_{exit} = \frac{T_w - T_{m,exit}}{T_w - T_{in}} = \exp\!\left(-\frac{\pi\,Nu\,\alpha\,L}{Q}\right)$$

Solving for the flow gives

$$\boxed{Q_{melt} = \frac{\pi\,Nu\,\alpha\,L}{\ln(1/\theta_{req})}},\qquad \alpha = \frac{k}{\rho c_p}$$

This result does not depend on bore diameter. It depends linearly on $L$ and on the polymer's $\alpha$. It *increases* with $T_w$, because $\theta_{req} = (T_w - T_{extrudable})/(T_w - T_\infty)$ grows. For PLA ($k\approx0.18$, $\alpha\approx 8\times10^{-8}$ m²/s, $L=18$ mm) it gives $Q\approx 7$–$10$ mm³/s for full melting. Real hotends (V6 ≈ 15, Volcano ≈ 25–30 mm³/s) exceed this because the polymer only needs to be extrudable, not fully melted, and the core can stay partly unmelted (Go et al., *Addit. Manuf.* 16 (2017); Mackay, *J. Rheol.* 62 (2018)).

**What the code computes** ([hotend.py:L252-259](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L252-L259)) is an empirical fit, not a Graetz solution:
$$Q_{melt} = 1.48\,L_{mm}\,\left(\tfrac{k_{eff,metal}}{115}\right)^{0.28}\left(\tfrac{d_n}{0.4}\right)^{0.45}\left(\tfrac{0.48}{e_v}\right)^{0.35}$$
The 1.48 mm³ s⁻¹ mm⁻¹ slope reproduces V6/Volcano data well. Its temperature and material dependence are wrong (see the findings table).

### 1.8 Nozzle pressure drop and push force (reference model vs. code)

**Reference: power-law fluid with the Rabinowitsch correction.** The viscosity law is $\eta = K\dot\gamma^{n-1}$. For each cylindrical segment:

$$\dot\gamma_a = \frac{4Q}{\pi R^3},\quad \dot\gamma_w = \dot\gamma_a\,\frac{3n+1}{4n},\quad \tau_w = K\dot\gamma_w^{\,n},\quad \Delta P = \frac{2L\tau_w}{R}
\;\Longleftrightarrow\; Q = \frac{\pi n R^3}{3n+1}\left(\frac{R\,\Delta P}{2KL}\right)^{1/n}$$

For the convergent cone, the lubrication approximation gives $\Delta P_{cone} = \frac{2K}{3n\tan\beta}\left(\frac{(3n+1)Q}{\pi n}\right)^{n}\left(R_2^{-3n}-R_1^{-3n}\right)$ (Bellini 2004; Osswald et al., *Int. Polym. Proc.* 33 (2018)). Temperature enters through an Arrhenius or WLF shift $a_T$ on $K$. The push force is $F = \Delta P_{tot}\,\pi d_f^2/4$.
Check: PLA with $K = 6000$ Pa·sⁿ and $n = 0.36$ at 20 mm³/s through an 18 mm × Ø2 mm chamber plus a 0.8 mm × Ø0.4 mm orifice gives ΔP = 1.79 MPa, so F ≈ 4.3 N. Measured forces are 20–40 N. The difference is the unmelted-core and entry (Bagley) losses, which is why the pressure limit and the melt limit are coupled.

**What the code computes** ([hotend.py:L262-265](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L262-L265)):
$Q_{press} = 1.55\,P_{max}[\text{MPa}]\,\phi^{-1/(2.2n)}\,(d_n/0.4)^{2.2}$, with $P_{max} = F_{max}/A_f$ (N/mm² = MPa ✅). This is linear in pressure. The comment above it claims $Q\propto P^{1/n} d^{3+1/n}$, which the code does not implement. No ΔP(Q), Rabinowitsch correction or push-force calculation exists.

### 1.9 Part cooling ([hotend.py:L279-281](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L279-L281))

$\theta_{max} = \text{clip}(42 + 18\ln(1 + 0.55\,\text{CFM}/c_d),\ 38,\ 78)$ and sag $= 1.45/(1 + 0.38\,\text{CFM}/c_d)$. Both are purely heuristic, with no Newtonian cooling, Biot or Nusselt basis.

### 1.10 Structural catalog formulas ([profiles.py](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py))

- Hollow rectangular/square tube (`_hollow_rect_tube`): exact rounded-corner area $A$, bending inertias $I_y, I_z$ (quarter-circle decomposition), and Bredt–Batho closed torsion $J = 4 A_m^2 t / s_m$ with rounded midline radius $r_m = \max(r_o - t/2, 0)$ (reduces to $(b-t)^3 t$ at $r_o = 0$) ✅. Verified to `< 0.2%` against 2D grid integration in `tests/test_carbon_fiber_gantry.py`.
- Rectangle (Roark Table 10.7, full dimensions): $J = ab^3\left[\tfrac13 - 0.21\tfrac ba\left(1 - \tfrac{b^4}{12a^4}\right)\right]$. This is within 0.2 % of the exact Saint-Venant series for MGN9, MGN12 and MGN15 ✅.
- Round rod: $I = \pi r^4/4$ and $J = \pi r^4/2$ ✅.
- Isotropic shear modulus: $G = E/[2(1+\nu)]$ ([materials.py:L45-49](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L45-L49)) ✅.
- Mahieux–Reifsnider (2002) single-transition form: $E(T)/E_{25} = \dfrac{(1-e_r)\exp[-(T_K/T_{ref})^m] + e_r}{(\cdot)|_{25^\circ C}}$, with temperatures in K ✅. At $T_g$ the code gives $E/E_{25}\approx0.39$ for ABS. The $T_{ref}$ shift, $0.32\max(0, HDT - T_g - 80)$, is an uncited fit.

**Cross-check against a `sectionproperties` warping FEM (2026-11-28, `tests/test_profile_sections_crosscheck.py`, optional `sections` extra).** Closed-form shapes are rebuilt from the catalog dimensions; the 2020 T-slot outline is cut from the Misumi HFSB5-2020 solid in the official Voron Trident assembly STEP by `scripts/derive_profile_sections.py` and stored in `tests/fixtures/profile_sections/extrusion_2020.json`.

| Profile | $A$ | $I_y$, $I_z$ | $J$ |
| :--- | :---: | :---: | :--- |
| Hollow tubes (`_hollow_rect_tube`, 14 entries) | exact | exact | Bredt–Batho is 0.8 % (1 mm wall, rounded corners) to 9.1 % (3 mm wall on 20 mm, sharp corners) **below** the FEM value, growing roughly linearly with $t/b$ |
| Round rods, flat bar (Roark) | exact | exact | within 0.2 % |
| `extrusion_2020` | 183 vs 182.2 mm² (+0.5 %) | 0.742 vs 0.7428 cm⁴ (−0.1 %) | **0.11 vs 0.078 cm⁴ (+40 %)** |

The 2020 area and bending values are confirmed. Its torsion constant, scaled from Bosch/item tables, is about 40 % above what the vendor outline gives; the test carries this as a strict `xfail` and the catalog is unchanged. Trial runs with $J = 0.078$ cm⁴ move nozzle twist angle by about +5 %, Y acceleration deflection by +3 to +6 %, and the nozzle pitch/twist mode by −1 to −2 % on the Voron 2.4 and Trident presets; the fundamental frequency moves by less than 0.1 %. No vendor outline was available locally for 1515, 2040, 3030, 4040 or 3060, so those remain unchecked.

### 1.11 Belt & stepper ([printer.py:L490-L648](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L490-L648))

- Transverse string mode: $f = \dfrac{1}{2L}\sqrt{T/\mu}$. The code matches the analytic value exactly (155.42 Hz at 25 N, 150 mm) ✅. Axial span stiffness is $k = EA/L$.
- Hybrid stepper: $T(\theta) = -T_h\sin(p\theta)$, so $k_\theta = pT_h$ with $p = N_{steps}/4$ (50 rotor teeth for a 1.8° motor) ✅. Electrical frequency is $\omega_e = p\,\omega_m$ ✅. Copper loss is $P = 2I_{rms}^2R$ for two phases ✅.

---

### 1.12 Pressure advance, filament-path compliance & ooze transient ([pressure_advance.py](../../src/printsim/thermal/pressure_advance.py))

**Model.** The nozzle is a viscous orifice fed through a spring. The push force $F(v)$ is the coupled Cross-WLF + Graetz curve of §1.8 as a function of filament speed $v$; the filament path stores $x = C\,F$ of filament as elastic compression:

$$\frac{dx}{dt} = v_{in}(t) - v_{out}\!\left(\frac{x}{C}\right),\qquad v_{out} = F^{-1}$$

At steady state $x = C\,F(v) \equiv A(v)$, the exact nonlinear advance curve. Klipper's linear law $e_{cmd} = e + k_{PA}\,\dot e$ matches it at one speed with $k_{PA} = A(v)/v$ (secant); the local pressure time constant is $\tau = C\,dF/dv$ (tangent). Units: $C$ [m/N] × $F/v$ [N·s/m] = s ✅. Because $F(v)$ is shear-thinning, $k_{PA}$ falls with flow until the melt-plug term of §1.8 takes over near the flow limit.

**Compliance terms (series, referred to filament travel at the drive gear).**

| Term | Expression | Inputs |
| :--- | :--- | :--- |
| Solid filament column | $L/(E_{\text{eff}}(T_c)\,A_f)$ | `extruder.filament_path_length_mm` (+ `bowden_tube_length_mm` for Bowden), `FilamentSpec.youngs_modulus_pa` (PrintDB `tensile_modulus_mpa`) with Mahieux–Reifsnider chamber thermal softening (and linear-elastic oedometric radial confinement $E_{\text{oed}} = E(1-\nu)/[(1+\nu)(1-2\nu)]$ for buckled direct-drive TPU) |
| PTFE Bowden tube stretch | $L_t/(E_{PTFE}\,A_t)$, $A_t = \tfrac{\pi}{4}(d_o^2 - d_i^2)$ | 4 mm OD tube, `bowden_tube_id_mm`, $E_{PTFE}$ = 0.5 GPa (PrintDB `materials/ptfe-gasket-sheet`) |
| Confined polymer above $T_g$ | $V/(K_T\,A_f^2)$ | $V$ = bore area × (melt zone + hot fraction of the heat break), $K_T$ from per-polymer two-domain Tait PVT |
| Drive-gear tooth indentation & stepper magnetic compliance | $C_{\text{gear}} + C_{\text{stepper}}$ | Hertz–Mindlin tooth indentation + extruder stepper magnetic torsional stiffness referred through gear ratio & drive-gear radius |
| Guide-clearance radial bowing & Bowden capstan friction | $C_{\text{bow}} + C_{\text{capstan}}$ | Lubinski–Mitchell guided column radial bowing + curved Bowden capstan friction ($\exp(\mu\theta)$) |

The Tait melt bulk modulus is $K_T = (B + p)\,[1 - C_T\ln(1 + p/B)]/C_T$ with $B = b_{3m}e^{-b_{4m}(T - b_5)}$ and $C_T = 0.0894$. Per-polymer two-domain Tait PVT coefficient sets (PLA, PETG, ABS, ASA, PA12-CF, TPU, PC) are hydrated from PrintDB (`pressure_advance.py`, CAL-16 calibration 2026-12-03), replacing the earlier ABS-only proxy; the report still records `melt_bulk_modulus_source`. Check: ABS at 230 °C gives $\beta_T = 4.03\times10^{-10}$ Pa⁻¹ at 0 Pa and $3.73\times10^{-10}$ at 20 MPa, the PrintDB worked example.

**Derived outputs.** Stored compression $x = k_{PA}\,v$; ooze volume after a hard stop without retraction $= x\,A_f$; depressurisation time $t = C\int dF/v$ (for a linear nozzle $RC\ln(1/\epsilon)$); retraction floor $= x + \varphi\,c$ (Bowden bend-clearance dead band, swept angle × diametral clearance); peak extra filament speed demanded by the advance term $= k_{PA}\,a_{xy}\,A_{bead}/A_f$.

**Transient solver.** `simulate_extrusion_transient` integrates the state equation over a nominal filament-speed profile with optional linear advance and Klipper's triangular smoothing kernel, using an exponential integrator on the locally linearised nozzle (exact for a linear nozzle with piecewise-constant input, unconditionally stable otherwise).

**Calibration & caveats (CAL-16, 2026-12-03).** Calibrated against community DD & Bowden tuned-$K$ benchmarks (PrintDB `references/dynamics/pressure-advance-compliance-benchmarks`, Ellis Print Tuning Guide, Voron DD/Bowden configs; `pressure_advance` trust raised 55% → 74% `calibrated`). **Uncited / empirically fitted constants**: `GLASSY_TOOTH_ELASTOPLASTIC_FACTOR = 14.0` (elastoplastic drive-gear tooth bite compliance multiplier), `DD_EXTRUDER_BODY_TEMP_RISE_K = 12.0` / `BOWDEN_EXTRUDER_BODY_TEMP_RISE_K = 8.0` (stepper thermal soak), and `_DD_ELASTOMER_NIP_GAP_M = 1.2 mm` (unconfined gear-nip entry). Remaining caveats: the 50 mm default direct-drive path length is an assumed value unless overridden; for flexible filament (TPU 95A), the straight-column Euler load is low so radial bore confinement dominates (oedometric $E_{\text{oed}} = 11.56\,E$ at $\nu = 0.485$, still unmeasured for partial-clearance PTFE bores).

**Tests** (`tests/test_pressure_advance.py`): first-order step response, exact cancellation of the lag by $k_{PA} = \tau$ on a ramp, ooze volume = stored compression, linear depressurisation time, closed-form compliance terms, the Tait worked example, monotonic trends (tube length, temperature, nozzle diameter), and PrintDB parity of the constants.

## 2. Audit Findings Table

| # | Severity | Location | Finding | Concrete fix |
|---|---|---|---|---|
| T1 | **CRITICAL BUG** | [profiles.py:L110](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L110), [L121](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L121), [L132](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L132), [L143](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L143), [L154](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L154) | The torsion constants of the open-slot T-slot extrusions are 3–5× too high. The catalog has 4040 J = 5.80 cm⁴ (J/I_p = 0.31). The Bosch Rexroth 40×40L datasheet gives I = 9.1 cm⁴ and **I_t = 1.3 cm⁴** (J/I_p = 0.07); only the closed-slot "1N" variant reaches 6.9. 2020, 2040, 3030 and 3060 all use the same J/I_p ≈ 0.23–0.31. J feeds `beam3d.py:182/283/306`, `sensitivity.py:672` and `builder.py:698/808`. The effect is that X-beam twist under toolhead CoG offset and frame torsional modes come out too stiff. | Use datasheet I_t values: 4040 ≈ 1.3e-8, 3030 ≈ 0.45e-8, 2020 ≈ 0.10e-8, 2040 ≈ 0.25e-8, 3060 ≈ 1.0e-8 m⁴ (≈0.07–0.08·I_p, scaled from Bosch/item tables). Better still, compute J from the vendor DXF with `sectionproperties` (warping analysis) and cite the part number. Add a test asserting J/(I_y+I_z) < 0.15 for `shape="extrusion"`. |
| T2 | **MODERATE** | [hotend.py:L252-259](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L252-L259) | The melt-zone flow has the wrong temperature trend. Because `pol_therm_factor ∝ e_v^-0.35` and $e_v$ grows with $T_p$, raising nozzle temperature lowers melt-limited flow (measured: PLA 30.8 → 28.5 mm³/s from 200 → 250 °C). Physically, and in CNC-Kitchen-style flow tests, higher superheat raises flow. Metal conductivity enters with exponent 0.28 and nozzle orifice with 0.45, while polymer diffusivity α, the real control parameter, is absent. | Implement §1.7: $Q = \pi Nu\,\alpha L/\ln(1/\theta_{req})$ with $\theta_{req} = (T_w - T_{ext})/(T_w - T_\infty)$, and calibrate one shape factor (≈3–4×, for the partially melted core) to V6/Volcano/Dragon data. This needs the filament fields from T4. Add a monotonic test: $\partial Q_{melt}/\partial T_p > 0$. |
| T3 | **MODERATE** | [hotend.py:L261-265](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L261-L265), [L275](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L275) | The code does not implement the power-law/Rabinowitsch physics its comment claims. $Q_{press}$ is linear in push force (margin 0.64/1.18/2.36 at 30/55/110 N), scales as $d^{2.2}$ (theory gives $d^{3+1/n}\approx d^{5.8}$), and its viscosity scaling $\phi^{-1/(2.2n)}$ is not $K^{-1/n}$. There is no ΔP(Q), no push-force output, and no temperature shift of viscosity. Optimizer sweeps over extruder force, nozzle diameter or temperature therefore follow non-physical trends. | Add `power_law_k_pa_sn`, `arrhenius_ea_j_mol` or WLF constants, and `t_ref_c` to `FilamentSpec`. Compute $\Delta P_{tot}(Q,T) = \Delta P_{chamber} + \Delta P_{cone} + \Delta P_{orifice}$ (+ Bagley entry) per §1.8, solve $\Delta P_{tot}(Q) = F_{max}/A_f$ by bisection, and report `required_push_force_n` at the target flow. Test against the closed-form Rabinowitsch pipe solution. |
| T4 | **MODERATE** | [filaments.py:L8-23](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/filaments.py#L8-L23) | `FilamentSpec` has no `thermal_conductivity_w_mk`, `power_law_k`, `melt_temp_c`/`T_ext`, or viscosity temperature-shift constants. Only a relative `viscosity_factor` exists. The brief's items (k, power_law_k, melt_temp_c) therefore cannot be verified, and Graetz/rheology models cannot be built. The filament k = 0.25 is hard-coded at [hotend.py:L114](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L114). | Add the fields with handbook values (k W/m·K: PLA 0.13–0.20, PETG 0.20, ABS 0.17, ASA 0.17, PA12-CF ≈0.3–0.4, TPU 0.2; K and n from capillary data such as NatureWorks 4043D and the Osswald rheology tables). Use `fil.thermal_conductivity_w_mk` and `ext.filament_diameter_mm` at hotend.py:L114. |
| T5 | **MODERATE** | [filaments.py:L84](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/filaments.py#L84), [L97](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/filaments.py#L97) | The glass transitions used for heat creep are wrong. PA12-CF has Tg = 95 °C, but neat PA12 Tg is 40–55 °C, and `materials.py:L303` uses 56 for the same polymer. TPU 95A has Tg = 65 °C, but its soft-segment Tg is about −30 to −40 °C (65 is closer to a softening/Vicat value). Heat-creep risk is under-reported for PA12-CF: the cold side reaches 39 °C against a 50 °C threshold that should be ~50 °C for the semicrystalline softening onset. | Rename the field to `softening_temp_c` (cold-throat creep threshold) and document it per polymer (amorphous: Tg; semicrystalline: Tg plus a crystalline softening onset, or Vicat). Make PA12-CF consistent with materials.py (Tg 50–56). For TPU use Vicat A ≈ 80–90 °C, documented as a softening threshold rather than Tg. |
| T6 | **MODERATE** | [hotend.py:L179-L190](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L179-L190), [L113-114](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L113-L114) | The heatbreak model treats the whole `heatbreak_length_mm` (12 mm in every example) as a thin Ti/SS tube, giving $R_{hb}\approx1000$ K/W and $\dot Q_{hb}\approx0.19$ W. In a real bi-metal heatbreak only a 1.5–3 mm throat is Ti/SS; the rest is Cu (2 mm Ti throat ≈ 169 K/W). The heat leak is then almost entirely the uncited 0.016 W/K `q_parasitic` term, so heatbreak material and wall barely affect $T_{cold}$ (35.3 °C for every polymer at its own print temperature). Downward enthalpy advection by moving filament ($Pe\sim10^3$) is also ignored. | Add `heatbreak_throat_length_mm` (default 2.0) with Cu or the heatsink alloy in series for the remainder. Derive $\dot Q_{par}$ from a gap radiation term $\sigma\varepsilon A F (T_h^4 - T_c^4)$ plus air-gap conduction instead of 0.016 W/K. Optionally add a filament advection term $\dot m c_p dT/dz$ to the FVM. |
| T7 | **MODERATE** | [hotend.py:L131-138](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L131-L138) | The FVM face conductance uses the arithmetic mean of kA. Across the Cu (kA≈0.099) ↔ Ti throat (kA≈1.2e-5) interface this shorts out half a cell at each end. The measured effective $R_{hb}$ is 823 vs 965 K/W exact (−15 %) at L=12 mm and 199 vs 241 K/W (−17 %) at 3 mm. Zone boundaries are also not aligned to faces (uniform `linspace`, 40 nodes over 55 mm), so a 3 mm throat gets only ~2 nodes. | Use the harmonic mean `g = 2*kA[i]*kA[i+1]/(kA[i]+kA[i+1])/dz` (Patankar §4.2.3). Build a non-uniform grid with faces exactly at the zone boundaries and at least 8 cells in the throat. Add a test: a pure-conduction rod with no convection must reproduce $R = \sum L_i/(k_iA_i)$ within 1 %. |
| T8 | **MODERATE** | [printer.py:L618-623](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L618-L623) | `effective_holding_torque_nm = T_h·tanh(1.1r)/tanh(1.1)` has initial slope 1.375 instead of 1. Below rated current, hybrid stepper torque is close to linear in I. At catalog run currents (r = 0.48–0.73) torque, and therefore $k_\theta = pT$ (`mechatronics.py:441`, `solvers.py:187`), is overestimated 1.14–1.26× (LDO 2504AC: 0.332 vs 0.264 N·m). | Make it linear below rated current: `T = T_h*r` for r ≤ 1, and `T_h*(1 + tanh(a*(r-1))/a)` (a≈1.5–2) for r > 1. Add a unit test for slope 1 at r→0 and T(1)=T_h. |
| T9 | **MODERATE** | [printer.py:L510-514](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L510-L514) | GT2-6 linear mass μ = 11.5 g/m is about 39 % too high. The widely used Gates/Voron value is ≈8.3 g/m (≈1.4 g/m per mm width). With the code's μ, the Voron 110 Hz @ 150 mm target maps to 12.5 N instead of ≈8.9 N, and belt transverse modes in `fea/components.py:233` are biased low by ≈15 %. | Set the base to 0.0083 kg/m and keep the width/core scaling. Cite Gates PowerGrip GT2 belt weight, and add a test that 110 Hz @ 150 mm gives 8.9 ± 0.5 N. |
| T10 | **FIXED (CF tubes)** / LIMITATION (`carbon_fiber_plate`) | [materials.py:L174-265](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L174-L265), [L433-447](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L433-L447) | CF gantry tube laminates are now CLT-consistent against Torayca T300/T700S/M40J datasheets: 3K 0/90 twill (`carbon_fiber_3k_twill`: E=64, G=4.6 GPa), UD-rich 80/20 0/90 (`carbon_fiber_tube` / `carbon_fiber_high_tg`: E=115, G=5.0 GPa, Tg=80/125 °C), ±45°/0° torsional high-Tg (`carbon_fiber_torsional_45`: E=87, G=15.7 GPa), and M40J HM ±45°/0° (`carbon_fiber_m40j_hm`: E=136, G=22.6 GPa, CTE=−0.5 ppm/K), with separate fiber vs. matrix shear retention near $T_g$. `carbon_fiber_plate` retains quasi-isotropic G=22 GPa for structural panels. | Locked down in `tests/test_carbon_fiber_gantry.py`. |
| T11 | **MINOR / LIMITATION** | [filaments.py:L48](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/filaments.py#L48), [L61](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/filaments.py#L61), [L74](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/filaments.py#L74) and the cp values | Amorphous PETG, ABS and ASA carry a latent heat of 32–38 kJ/kg. They have no melting endotherm (ΔH_f ≈ 0), so $e_v$ is too high by ≈10 %. The cp values for ABS/ASA/PETG (1400–1450) are room-temperature solid values; the 25 → T_p average is ≈1.7–1.9 kJ/kg·K (melt cp ≈ 2.0–2.1), so $e_v$ is too low by ≈20 %. The two errors partly cancel. | Set L_f = 0 for amorphous polymers. Use $\bar c_p$ over [T∞, T_p] (or an enthalpy-temperature table from the Polymer Handbook or DSC data). For PLA use L_f ≈ 10–35 kJ/kg (typical filament crystallinity). |
| T12 | **MINOR / LIMITATION** | [hotend.py:L205](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L205), [L220](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L220) | `steady_loss_w` and the heat-up loss coefficient both leave out `q_parasitic_w` (≈3 W, the largest leak), even though it is used for $T_{cold}$. Steady loss is therefore underestimated by ≈30–40 % and the available melt power overestimated. | Make `steady_loss_w = q_hb + q_par + q_conv` and include 0.016 W/K (or the T6 radiation model) in `p_loss`. |
| T13 | **MINOR / LIMITATION** | [hotend.py:L231](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L231), [L241](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L241), [L42](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L42) | `bed_target` is computed but never used: the loop always targets 100 °C. `heatup_time_215c_s` actually reports heat-up to the filament print temperature. Bed C uses only the plate (no heater mat, magnet or PEI). `target_temp_c` is never checked against `he.max_temp_c`. | Either use `bed_target` or rename consistently. Rename the field to `heatup_time_s` while keeping the old key as an alias. Add a heater-mat/PEI mass. Warn or clamp when T_target > max_temp_c. |
| T14 | **MINOR / LIMITATION** | [hotend.py:L105](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L105), [L109](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L109), [L115](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L115) | Per-node ambient conductances (0.004/0.003/0.002 W/K) are fixed per node rather than $hP\Delta z$, so total convective loss scales with node count. The FVM profile is diagnostic only and is not used for creep or loss. | Use `g_amb[i] = h_zone * perimeter_zone * dz` and drive `cold_side_temp_c` from the FVM so there is one model. |
| T15 | **MINOR / LIMITATION** | [hotend.py:L279-281](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L279-L281) | Overhang and bridge models are uncited heuristics in CFM, with no duct exit velocity, Nu or Biot terms. | Low priority: use $h\approx Nu\,k_{air}/D$ from a nozzle-jet correlation (`ht` package) and a cooling-time-vs-layer-time criterion. |
| T16 | **MINOR / LIMITATION** | [printer.py:L322-407](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L322-L407) vs [materials.py](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py) | HDT is duplicated across the two catalogs and disagrees: ABS 95 vs 88, PA12-CF 155 vs 135, PET-CF 182 vs 185, PPA-CF 196 vs 210, PPS-CF 235 vs 252 (and its name says "235 °C" while materials.py says "260 °C HDT"). | Derive `GANTRY_BRACKET_CATALOG[*]["hdt_c"]` and `youngs_modulus_gpa` from `MATERIAL_CATALOG` so there is a single source of truth. |
| T17 | **MINOR / LIMITATION** | [profiles.py:L188-190](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L188-L190) | MGN rails are modelled as solid rectangles. Area is too high against HIWIN rail mass (MGN9: 58.5 vs ≈48 mm²; MGN12: 96 vs ≈83 mm²; MGN15: 150 vs ≈135 mm²), so I is overestimated ≈15–25 %. | Use HIWIN catalog mass/area, or a `sectionproperties` model of the grooved profile. |
| T18 | **MINOR / LIMITATION** | [materials.py:L373-402](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L373-L402), [L403-417](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L403-L417) | PMMA and PC have `tg_c=None`, so `modulus_retention_at_temp` returns 1.0 even in a 60–120 °C chamber. ACM/Dibond: **fixed 2026-11-30**, now a `SandwichPanelSection` (membrane 14 GPa, bending-equivalent 38.4 GPa at 3 mm from the 3A Composites data sheet E·I; through-thickness R from the data sheet, k 1.2 → 0.375 W/mK). | Set PMMA tg_c 105 / HDT 95 and PC tg_c 147 / HDT 130. ACM part done (`schema/materials.py` `SandwichPanelSection`). |
| T19 | **MINOR / LIMITATION** | [printer.py:L712-722](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L712-L722), [L503-507](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L503-L507), [L259-269](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L259-L269) | 17HS19-2004S1 rotor inertia is 6.8e-6; the datasheet gives 82 g·cm² = 8.2e-6 kg·m². Belt EA bases (26/42/78 kN for GT2-6) are plausible but have no cited source. Expanding PU foam E = 20 MPa suits rigid 45 kg/m³ foam but is high for "acoustic" foam (≈0.1–5 MPa). The `dynamic_voltage_efficiency` form is heuristic. | Update the inertia. Cite the Gates 2MGT specific-stiffness table (or a measured value) for EA. Lower PU foam E to ≈5 MPa or rename the entry to rigid foam. |
| V1 | **VERIFIED** | [materials.py:L81-266](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L81-L266) | Metals (Al 6063-T5/6061-T6/7075-T6/MIC-6/ATP-5, 4140, 304, Ti-6Al-4V, C360, C110, tool steel): E, ν, ρ, σ_y, k, c_p and α all fall within ±3 % of MatWeb/ASM values, and G = E/2(1+ν) exactly. 5052 G = 25.9 GPa is the MatWeb-listed value (2 % below isotropic, acceptable). PMMA, PC and ACM G match the isotropic relation. | — |
| V2 | **VERIFIED** | [materials.py:L267-371](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/materials.py#L267-L371) | Printed polymers: ABS (E 2.1 GPa, Tg 102, α 85e-6), PA12-CF (Tg 56), PET-CF (Tg 78), PPA-CF (Tg 130), PPS-CF (Tg 98, HDT 252) all match TDS ranges. Retention is 1.0 at 25 °C, monotonic, and ≈0.39 at Tg for ABS. | — |
| V3 | **VERIFIED** | [profiles.py:L33-96](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L33-L96), [L101-155](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/profiles.py#L101-L155) | Bredt–Batho tube J, the Roark rectangle J (≤0.2 % from the exact series) and the rod I/J are correct. Extrusion A and I values sit within ±10 % of vendor tables. They are self-consistent: 2040 ≈ 2×2020 by parallel axis (4.60 vs 4.55 cm⁴) and 3060 ≈ 2×3030 (21.56 vs 21.2). The 4040 I of 9.30 matches Bosch 40×40L (9.1). The CNC 20×20 beam (A=118 mm²) implies a 1.53 mm wall with I = 0.647 cm⁴, matching the stated 0.64 ✅. | — |
| V4 | **VERIFIED** | [hotend.py:L180-190](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L180-L190), [L207-228](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L207-L228), [L246-250](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/thermal/hotend.py#L246-L250) | Annular area and R_hb (1013.5 K/W) match the hand calculation. The series cold-node balance is correct; the FVM first heatsink node equals the analytic $T_{cold}$ for all six filaments. The transient Euler step is stable (Δt/τ ≈ 8e-4) and the heat-up time agrees with the lumped estimate. Heater-limited flow is dimensionally correct. | — |
| V5 | **VERIFIED** | [printer.py:L523-530](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L523-L530), [L612-648](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L612-L648), [L129-243](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L129-L243), [L295-318](file:///Users/jumpybeetroot/Projects/printsim/src/printsim/schema/printer.py#L295-L318) | The pluck-frequency formula is exact. Pitch radius $= Np/2\pi$ ✅; pole pairs $=N/4$ ✅; $k_\theta = pT$ ✅; copper loss $2I^2R$ ✅. Bed-mount stiffnesses are the right order: a Hertz Ø8 mm steel ball at 50 N gives ≈25 N/µm per contact against 32 kN/mm; 70A silicone with EA/L ≈ 67 N/mm against 48. Feet, epoxy granite (E 30 GPa, ρ 2250), UHPC/grout (40 GPa, 2350), lead shot bulk density (0.6×11340 = 6800) and silica sand (1550) are all realistic. | — |

> [!NOTE]
> Outside this audit's scope, flagged for the FEA auditor: `fea/beam3d.py:306` computes torsional shear stress as `T·r_eff/J`, which is the circular-section formula. Open T-slot sections need τ ≈ T·t_max/J, and closed tubes need T/(2A_m t).

---

## 3. Recommended Ground-Truth Tests (to add in `tests/`)

1. **FVM conduction benchmark:** Set convection to zero, apply Dirichlet conditions at both ends of a 3-material rod, and require $R_{eff} = \sum L_i/(k_iA_i)$ within 1 %. This fails today (−15 %).
2. **Melt flow monotonicity:** $Q_{melt}(T_p+20) > Q_{melt}(T_p)$, and $Q_{melt}\propto L$. The first fails today.
3. **Rabinowitsch pipe:** Once implemented, ΔP(Q) must match the closed-form power-law pipe solution, and doubling $F$ must scale $Q$ by $2^{1/n}$ in the nozzle-dominated limit.
4. **Profile sanity:** For `shape="extrusion"`, require J/(I_y+I_z) < 0.15. For tubes, require Bredt J within 2 % of the thin-wall formula.
5. **Stepper:** `effective_holding_torque_nm` must have slope 1 at small current and equal T_h at rated current.
6. **Belt:** 110 Hz at 150 mm must give 8.9 ± 0.5 N for GT2-6 fiberglass.

## 4. References

Patankar, *Numerical Heat Transfer and Fluid Flow* (1980) §4.2 · Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, 7th ed., §8.4 (Graetz, Nu = 3.66) · Bird, Armstrong & Hassager, *Dynamics of Polymeric Liquids* Vol. 1 (power-law, Rabinowitsch–Mooney) · Bellini et al., *J. Manuf. Sci. Eng.* 126 (2004) · Osswald, Puentes & Kattinger, *Addit. Manuf.* 21 (2018) · Go, Schiffres, Stevens & Hart, *Addit. Manuf.* 16 (2017) · "Investigating pressure advance algorithms for filament-based melt extrusion additive manufacturing: theory, practice and simulations", *Rapid Prototyping Journal* (2019) 830–839, DOI 10.1108/RPJ-10-2018-0275 · Klipper `docs/Pressure_Advance.md` & `kin_extruder.c` · Kazmer, Colon, Peterson & Kim, *Addit. Manuf.* 46 (2021) 102106 (ABS Tait pvT) · Mackay, *J. Rheol.* 62 (2018) · Mahieux & Reifsnider, *J. Mater. Sci.* 37 (2002) · Roark's *Formulas for Stress and Strain* 8th ed. Table 10.7 · Bosch Rexroth strut profile catalog (40×40L: I = 9.1 cm⁴, I_t = 1.3 cm⁴) · MatWeb (metal/polymer constants) · HIWIN MGN rail catalog · Gates PowerGrip GT2 belt data · StepperOnline 17HS19-2004S1 datasheet.

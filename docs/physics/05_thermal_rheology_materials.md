# 05 — Hotend Thermal, Melt Rheology & Material/Hardware Catalog Audit

**Scope:** `src/printsim/thermal/melt_pde.py`, `src/printsim/thermal/hotend.py`, `src/printsim/thermal/filaments.py`, `src/printsim/thermal/pressure_advance.py`, `src/printsim/kb/hotend_flow_benchmarks.py`, `src/printsim/schema/materials.py`, `src/printsim/schema/profiles.py`, and the hardware catalogs in `src/printsim/schema/printer.py`.
**Method:** I read every line of the files above. I re-derived the models by hand and ran one numerical audit script, `uv run python …/scratch/audit_thermal.py`. That script checks every material, profile, stepper and belt variant, plus all six filaments through `simulate_hotend_thermal` on `examples/corexy_voron_style.yaml`. I compared the results with closed-form solutions and with vendor and handbook data. No `src/` or `tests/` file was changed.

---

## 1. Governing Equations, Dimensional Checks & Assumptions

### 1.1 Heatbreak conduction ([hotend.py](../../src/printsim/thermal/hotend.py))

$$A_{hb} = \pi\left(r_o^2 - r_i^2\right),\quad r_o = r_i + t_w,\qquad R_{hb} = \frac{L_{hb}}{k_{hb}A_{hb}}\;\left[\frac{\text{m}}{\text{W m}^{-1}\text{K}^{-1}\,\text{m}^2} = \text{K/W}\right]$$

Hand check on the default Ti-6Al-4V part (ID 2 mm, wall 0.25 mm, L 12 mm): $A = 1.767\ \text{mm}^2$ and $R = 1013.5\ \text{K/W}$. The code returns 1013.5 K/W. ✅

### 1.2 Cold-side energy balance

The heatbreak and the lumped parasitic block-to-sink path conduct heat in parallel. The heatsink rejects their combined heat to ambient through its resistance $R_{hs}$. With the existing empirical $G_{par}=0.016$ W/K,

$$G_{bs} = 1/R_{hb} + G_{par},\qquad G_s = (1/G_{bs}+R_{hs})^{-1},\qquad \dot Q_s=G_s(T_h-T_\infty),\qquad T_{cold}=T_\infty+\dot Q_s R_{hs}.$$

At equilibrium the total power entering the sink equals the power it rejects. The heat-creep criterion compares the resulting cold temperature with the filament's softening threshold minus 6 °C. [Hotend solver](../../src/printsim/thermal/hotend.py)

### 1.3 1-D axial finite-volume profile ([hotend.py](../../src/printsim/thermal/hotend.py))

Steady fin equation, discretised on $n=40$ uniform nodes:

$$\frac{d}{dz}\!\left(kA\,\frac{dT}{dz}\right) - g_{amb}'(T - T_\infty) = 0
\;\Rightarrow\; \sum_{nb} G_{i,nb}(T_i - T_{nb}) + g_{amb,i}(T_i - T_\infty) = S_i,\qquad G_{i,i+1} = \frac{(kA)_{i+1/2}}{\Delta z}$$

The heater block is held at temperature by a penalty Dirichlet condition ($G_{pen}=10^4$ W/K). The heatsink distributes $1/R_{hs}$ over its cells. The parasitic path links the heater block to the first two heatsink cells with 65% and 35% of $G_{par}$. Each link removes from the block exactly the heat that enters the corresponding sink cell. Adjacent cells use the sum of their two half-cell resistances to calculate the conductance across a material interface. [Axial conduction solver](../../src/printsim/thermal/hotend.py)

### 1.4 Transient heat-up ([hotend.py](../../src/printsim/thermal/hotend.py))

$$C\frac{dT}{dt} = P_{in}(t) - (G_s + G_{ext})(T - T_\infty),\qquad C = m_{blk}c_{blk} + m_{noz}c_{noz} + 2.5\ \text{J/K}.$$

The block and nozzle lose heat directly to ambient with $G_{ext}=0.050$ W/K. A forward Euler step of 0.25 s advances the transient. The same loss coefficient sets the steady heater duty, the reachability condition and the remaining power for melting filament. An unreachable setpoint and a reachable setpoint beyond the 300 s observation window each have a null heat-up time and a distinct status. The hardware temperature rating independently bounds usable extrusion flow. Heat-up results still describe the requested physical setpoint above that rating.

### 1.5 Bed heat-up ([hotend.py](../../src/printsim/thermal/hotend.py))

$C_{bed}\dot T = P - h A (T - T_\infty)$, with $h = 14$ W m⁻² K⁻¹ (natural convection plus radiation from the top face only) and $C_{bed} = m_{plate}c_{plate}$.

An explicit bed setpoint overrides the filament profile. Omitting it uses the filament bed temperature with a 60 °C floor. The chamber, structural assembly, plate stress and heat-up report use the same resolved temperature during an evaluation. Serialized specs omit automatic setpoints so switching filament continues to select its bed target. The chamber includes heat transfer and thermal mass for each installed panel and uses the open-face exchange coefficient for removed panels.

### 1.6–1.8 Coupled 2D Axisymmetric Melt-Flow PDE, 1D Metal Wall FVM & Operating Ceilings ([melt_pde.py](../../src/printsim/thermal/melt_pde.py), [hotend.py](../../src/printsim/thermal/hotend.py))

**Superseded the earlier lumped Graetz, Osswald plug-resistance, and harmonic-$k_{\text{eff}}$ approximations (2026-12-05).** At any steady volumetric flow $Q$, `solve_hotend_melt_pde()` marches a coupled 2D axisymmetric non-isothermal finite-volume PDE axially through the barrel, optional split-core insert (`cht`, `revo_hf`, `hf_core`), converging cone, and cylindrical orifice land, iteratively coupled to a 1D segmented axial metal wall conduction FVM:

1. **Clustered radial energy equation** (power-law radial spacing $\xi_k = 1 - (1 - k/N_r)^{1.35}$, implicit Thomas tridiagonal):
   $$\rho(T)\,c_{p,\text{eff}}(T)\,u(r)\,\frac{\partial T}{\partial z} = \frac{1}{r}\frac{\partial}{\partial r}\!\left(r\,k_p\,\frac{\partial T}{\partial r}\right) + \eta(T,\dot\gamma)\,\dot\gamma^2 + \dot q_{\text{ext}}$$
   with temperature-dependent apparent heat capacity $c_{p,\text{eff}}(T) = c_p(T) + L_f\,\text{sech}^2((T - T_m)/\Delta T_m)/(2\Delta T_m)$ (zero $L_f$ for amorphous ABS/ASA/PETG/TPU).
2. **Exact non-isothermal radial momentum** (`_solve_slice_momentum`): for any axial pressure gradient $G = -dP/dz$, $\tau(r) = \tfrac{1}{2} G r$ is inverted cell-by-cell through Cross-WLF (or Carreau–Yasuda for literature cross-checks) viscosity $\eta(T_i, \dot\gamma_i, P)$, integrating $\dot\gamma_i(G)$ radially inward to match $Q = 2\pi\int_0^R u(r)\,r\,dr$ via analytical log-Newton iterations (converging in 4–6 steps; matches exact Newtonian Hagen–Poiseuille $8\eta_0 LQ/(\pi R^4)$ within `< 1%`).
3. **Eccentric unwetted air gap & sub-slice meniscus wetting (Kattinger et al., *Addit. Manuf.* 2023):** Upstream of wetting ($T_{\text{skin}} < T_{\text{wet}}$), the solid filament travels as an unsplit rod ($u = Q/A_f$) separated from the bore wall by an eccentric air annulus ($h_{\text{gap}} = k_{\text{air}} / (g\sqrt{1 - e^2}) + 4\varepsilon\sigma T_m^3$). At the exact sub-slice crossing $T_{\text{skin}} = T_{\text{wet}}$, enthalpy is remapped onto the bore radius with meniscus recirculation film heating and smooth fractional sub-slice marching.
4. **Converging-cone extensional dissipation & split-core geometry:** Inside the tapered nozzle cone (half-angle $\beta$), local extensional strain rate $\dot\varepsilon(r) = 2u(r)\tan\beta / r$ contributes Cogswell/Trouton dissipation $\dot q_{\text{ext}} = \text{Tr}\,\eta_{\text{eff}}\,\dot\varepsilon^2$ (replacing double-counted Bagley factors). CHT / Revo HF / HF3 cloverleaf split channels apply an enthalpy-conserving radial fold onto the central divider blade, divider fin efficiency $\eta_{\text{fin}} = \tanh(mL)/(mL)$, and non-circular duct hydraulic drag scaling.
5. **1D segmented axial metal wall conduction & sock/fan calorimetry:** Separate axial conductances for heater block ($k_{\text{block}}$) vs exposed protruding nozzle hex/tip ($k_{\text{nozzle}}$, $L_{\text{exp}} \approx 4.5$–$5.5$ mm, unheated) connected through M6 thread contact resistance (`boron_nitride` vs `dry`) capture hardened-steel tip droop without falsely collapsing long Cu blocks (`peopoly_lancer_long`). External printing heat loss (`printing_heat_loss_w`) couples block insulation (`silicone_sock`, `ti_shield`, `none`) with forced part-cooling airflow, while fan-OFF `steady_heat_loss_w` governs quiescent heat-up reachability.
6. **Three coupled physical operating ceilings (`solve_hotend_operating_limits`):**
   - **Extruder push force ($Q_{\text{force}}$):** $F(Q) = \Delta P_{\text{tot}}(Q)\,A_f \le \min(F_{\text{ext,max}}, F_{\text{bite}})$, paired with CNC Kitchen gear-slip `extrusion_efficiency_pct()`.
   - **Core melt quality / Cool Center ($Q_{\text{melt}}$):** $T_{\text{exit,mean}} \ge T_{\text{weld}}$ **and** centerline $T_{\text{exit,core}} \ge T_{\text{core,min}}$, reproducing Bondtech's 2022 0.8→1.8 mm standard-bore flow plateau/drop and its CHT cure.
   - **Heater steady & burst power ($Q_{\text{power}}$, $Q_{\text{burst}}$):** steady duty $\le 95\%$ of $P_{\text{htr}}$ (reserving 5% PID headroom against airflow gusts), plus 3 s transient block thermal-mass burst capacity ($\Delta T = 5$ K).

**Benchmark validation (`uv run printsim flow-benchmark`, `data/touchstones/hotend_flow_benchmarks.yaml`):**
- **29 real-world flow benchmarks (8 calibration / 21 holdout):** **9.85% overall MAPE**, **9.14% holdout MAPE** across E3D V6/Volcano/Revo/Revo HF, Bambu X1 Stock/CHT, Bondtech Copperhead Std/CHT (0.4–1.8 mm × 205–245 °C), Dragon HF, Rapido 2 HF/UHF, Chube Compact/Conduction, Peopoly Lancer Long, Goliath Air, and Monolith HF3.
- **39 zero-fit load-cell force points:** **12.8% mean MAPE** — Kattinger (2023) PS486N 11-pt **7.1% MAPE** (X-ray CT wetted `94/81/63%` vs `95/75/55%`); Colón Quintana (2021) PLA **14.3%**, ABS **17.0%**.
- **3D Navier-Stokes CFD (CloakedWayne Monolith 45 mm straight vs HF3):** **2.35 °C mean exit temperature MAE**.
- **Calorimetry (CNC Kitchen 6-pt Revo 40 W sock × fan):** **2.25 pp duty MAE**.
- **Controlled same-machine A/B sweeps:** **9/9 direction matches**.

### 1.9 Part cooling ([hotend.py](../../src/printsim/thermal/hotend.py))

$\theta_{max} = \text{clip}(42 + 18\ln(1 + 0.55\,\text{CFM}/c_d),\ 38,\ 78)$ and sag $= 1.45/(1 + 0.38\,\text{CFM}/c_d)$. Both are purely heuristic, with no Newtonian cooling, Biot or Nusselt basis.

### 1.10 Structural catalog formulas ([profiles.py](../../src/printsim/schema/profiles.py))

- Hollow rectangular/square tube (`_hollow_rect_tube`): exact rounded-corner area $A$, bending inertias $I_y, I_z$ (quarter-circle decomposition), and Bredt–Batho closed torsion $J = 4 A_m^2 t / s_m$ with rounded midline radius $r_m = \max(r_o - t/2, 0)$ (reduces to $(b-t)^3 t$ at $r_o = 0$) ✅. Verified to `< 0.2%` against 2D grid integration in `tests/test_carbon_fiber_gantry.py`.
- Rectangle (Roark Table 10.7, full dimensions): $J = ab^3\left[\tfrac13 - 0.21\tfrac ba\left(1 - \tfrac{b^4}{12a^4}\right)\right]$. This is within 0.2 % of the exact Saint-Venant series for MGN9, MGN12 and MGN15 ✅.
- Round rod: $I = \pi r^4/4$ and $J = \pi r^4/2$ ✅.
- Isotropic shear modulus: $G = E/[2(1+\nu)]$ ([materials.py](../../src/printsim/schema/materials.py)) ✅.
- Mahieux–Reifsnider (2002) single-transition form: $E(T)/E_{25} = \dfrac{(1-e_r)\exp[-(T_K/T_{ref})^m] + e_r}{(\cdot)|_{25^\circ C}}$, with temperatures in K ✅. At $T_g$ the code gives $E/E_{25}\approx0.39$ for ABS. The $T_{ref}$ shift, $0.32\max(0, HDT - T_g - 80)$, is an uncited fit.

**Cross-check against a `sectionproperties` warping FEM (2026-11-28, `tests/test_profile_sections_crosscheck.py`, optional `sections` extra).** Closed-form shapes are rebuilt from the catalog dimensions; the 2020 T-slot outline is cut from the Misumi HFSB5-2020 solid in the official Voron Trident assembly STEP by `scripts/derive_profile_sections.py` and stored in `tests/fixtures/profile_sections/extrusion_2020.json`.

| Profile | $A$ | $I_y$, $I_z$ | $J$ |
| :--- | :---: | :---: | :--- |
| Hollow tubes (`_hollow_rect_tube`, 14 entries) | exact | exact | Bredt–Batho is 0.8 % (1 mm wall, rounded corners) to 9.1 % (3 mm wall on 20 mm, sharp corners) **below** the FEM value, growing roughly linearly with $t/b$ |
| Round rods, flat bar (Roark) | exact | exact | within 0.2 % |
| `extrusion_2020` | 183 vs 182.2 mm² (+0.5 %) | 0.742 vs 0.7428 cm⁴ (−0.1 %) | **0.11 vs 0.078 cm⁴ (+40 %)** |

The 2020 area and bending values are confirmed. Its torsion constant, scaled from Bosch/item tables, is about 40 % above what the vendor outline gives; the test carries this as a strict `xfail` and the catalog is unchanged. Trial runs with $J = 0.078$ cm⁴ move nozzle twist angle by about +5 %, Y acceleration deflection by +3 to +6 %, and the nozzle pitch/twist mode by −1 to −2 % on the Voron 2.4 and Trident presets; the fundamental frequency moves by less than 0.1 %. No vendor outline was available locally for 1515, 2040, 3030, 4040 or 3060, so those remain unchecked.

### 1.11 Belt & stepper ([printer.py](../../src/printsim/schema/printer.py))

- Transverse string mode: $f = \dfrac{1}{2L}\sqrt{T/\mu}$. The code matches the analytic value exactly (155.42 Hz at 25 N, 150 mm) ✅. Axial span stiffness is $k = EA/L$.
- Hybrid stepper: $T(\theta) = -T_h\sin(p\theta)$, so $k_\theta = pT_h$ with $p = N_{steps}/4$ (50 rotor teeth for a 1.8° motor) ✅. Electrical frequency is $\omega_e = p\,\omega_m$ ✅. Copper loss is $P = 2I_{rms}^2R$ for two phases ✅.

---

### 1.12 Pressure advance, filament-path compliance & ooze transient ([pressure_advance.py](../../src/printsim/thermal/pressure_advance.py))

**Model.** The nozzle is a viscous orifice fed through a spring. The push force $F(v)$ is the coupled Cross-WLF + Graetz curve of §1.8 as a function of filament speed $v$; the filament path stores $x = C\,F$ of filament as elastic compression:

$$\frac{dx}{dt} = v_{in}(t) - v_{out}\!\left(\frac{x}{C}\right),\qquad v_{out} = F^{-1}$$

At steady state $x = C\,F(v) \equiv A(v)$, the exact nonlinear advance curve. Klipper's linear law $e_{cmd} = e + k_{PA}\,\dot e$ matches it at one speed with $k_{PA} = A(v)/v$ (secant); the local pressure time constant is $\tau = C\,dF/dv$ (tangent). Units: $C$ [m/N] × $F/v$ [N·s/m] = s ✅. Because $F(v)$ is shear-thinning, $k_{PA}$ falls with flow until the melt-plug term of §1.8 takes over near the flow limit.

Pressure-advance estimation requires a reachable target and positive sustainable flow. A failed heat balance or zero-flow hotend produces no pressure-advance recommendation.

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

**Transient solver, directional friction hysteresis, and PA controller models.** `simulate_extrusion_transient` integrates the state equation over a nominal filament-speed profile using an exponential integrator on the locally linearised nozzle (exact for a linear nozzle with piecewise-constant input, unconditionally stable otherwise). It supports:
- **Klipper linear PA** (`pa_model="linear"` with triangular smoothing kernel),
- **Mass-conserving 3-phase Dual PA** (`pa_model="dual"`, PrintDB `references/dynamics/dual-pressure-advance-and-loadcell-pa-calibration`): push slope $da/dt = k_{\text{push}}\,\dot v$ on acceleration, linear cruise settle toward $k_{\text{pull}}\,v$ at rate $|k_{\text{push}} - k_{\text{pull}}|\,v / t_{\text{settle}}$ (imposing $\Delta Q / Q = -(k_{\text{push}} - k_{\text{pull}})/t_{\text{settle}}$ during settle), and pull slope $k_{\text{pull}}$ on deceleration (releasing any unsettled short-line remainder at deceleration onset so $a \to 0$ whenever $v \to 0$; reduces identically to linear PA when $k_{\text{pull}} = k_{\text{push}}$),
- **Kalico nonlinear PA** (`pa_model="tanh"` or `"recipr"`, PrintDB `references/dynamics/nonlinear-pressure-advance-kalico`): C¹ quintic velocity smoothing window $w(\tau) = \frac{30}{T_s}(\frac{1}{4} - (\tau/T_s)^2)^2$, saturating advance $A(v_s) = a_{\text{lin}}v_s + b\tanh(v_s/v_l)$ or $a_{\text{lin}}v_s + b v_s/(v_s + v_l)$ (active only for $v_s > 0$), and timing look-ahead `time_offset_s`,
- **Directional guide/heatbreak friction hysteresis** (`hysteresis_friction_n`, default `0.0`): smooth Coulomb friction opposing drive motion $f_{\text{fric}} = f_h \tanh(v_{\text{in}}/v_{\text{slip}})$ tapered smoothly near zero compression so $F_{\text{nozzle}} = \max(F_{\text{el}} - f_{\text{fric}}\,F_{\text{el}}/(F_{\text{el}} + 0.25\,f_h),\,0) \ge 0$, preserving zero-speed ooze and compression stability while capturing directional loading/unloading asymmetry.

**Virtual load-cell pulse PA calibration & controller comparison.** `simulate_pa_loadcell_pulse` implements the PIRO-FALL / PIRO-AREA / PIRO-EDGE alternating slow-to-fast-to-slow pulse protocol (`1.8` ↔ `12.0 mm³/s`, `0.6 s` fast / `1.0 s` slow, `5000 mm/s²`, `40 ms` smoothing, `150 ms` post-step integration window, optional `hysteresis_friction_n` and `sensor_delay_s`), solving for normalized force-error zero-crossings (`piro_fall_pa_s`, `piro_rise_pa_s`, `piro_area_pa_s`), the 40 ms moving-mean post-deceleration dip limit (`piro_edge_pa_s`), true nozzle outflow zero-crossings (`true_outflow_rise_pa_s`, `true_outflow_fall_pa_s`), push/pull asymmetry, force-vs-outflow bias, and 10%-crossing timing offset (`estimated_time_offset_s`). `compare_pa_controllers` (with `fit_kalico_nonlinear_pa` exact 2×2 NNLS curve fitting) benchmarks `none`, `linear`, `dual`, and `kalico_recipr`/`kalico_tanh` side by side on a `0 → 200 → 50 → 200 → 0 mm/s` corner + short-line pulse profile, reporting RMS flow error, peak corner excess/missing filament, steady-state cruise settle flow error, and net volume conservation error.

**Calibration & caveats (CAL-16, updated 2026-12-11).** Calibrated against 22 empirical DD & Bowden tuned-$K$ touchstones in PrintDB (`references/dynamics/pressure-advance-compliance-benchmarks`, `tests/test_pressure_advance_benchmarks.py`, **16.3% MAPE**; `pressure_advance` trust raised 55% → 74% → **82%** `calibrated`). **Uncited / empirically fitted constants**: `GLASSY_TOOTH_ELASTOPLASTIC_FACTOR = 14.0` (elastoplastic drive-gear tooth bite compliance multiplier), `DD_EXTRUDER_BODY_TEMP_RISE_K = 12.0` / `BOWDEN_EXTRUDER_BODY_TEMP_RISE_K = 8.0` (stepper thermal soak), and `_DD_ELASTOMER_NIP_GAP_M = 1.2 mm` (unconfined gear-nip entry). Remaining caveats: the 50 mm default direct-drive path length is an assumed value unless overridden (resolved from CAD when a baked toolhead is active); for flexible filament (TPU 95A), the straight-column Euler load is low so radial bore confinement dominates (oedometric $E_{\text{oed}} = 11.56\,E$ at $\nu = 0.485$, still unmeasured for partial-clearance PTFE bores).

**Tests** (`tests/test_pressure_advance.py`): first-order step response, exact cancellation of the lag by $k_{PA} = \tau$ on a ramp, ooze volume = stored compression, linear depressurisation time, closed-form compliance terms, the Tait worked example, monotonic trends (tube length, temperature, nozzle diameter), Dual PA identity/mass-conservation/settle-perturbation checks, directional hysteresis monotonicity and bounds, virtual load-cell PIRO pulse calibration (zero-hysteresis PETG $k_{\text{rise}} > k_{\text{fall}}$, positive force-vs-outflow bias, sensor-delay tracking), PA controller comparison, and PrintDB parity of all hydrated constants.

## 2. Audit Findings Table (Nov 2026 Audit + Current Resolution Status)

| # | Severity / Status | Location | Finding | Resolution / Concrete fix |
|---|---|---|---|---|
| T1 | **FIXED** *(was CRITICAL)* | [profiles.py](../../src/printsim/schema/profiles.py) | Open-slot T-slot extrusion torsion constants $J$ were 3–5× too high ($J/I_p \approx 0.23\text{–}0.31$). | Replaced with Bosch/Misumi open-slot datasheet $I_t$ values ($J/I_p < 0.15$); `extrusion_2020` cross-checked via `sectionproperties` in `tests/test_profile_sections_crosscheck.py`. |
| T2 | **FIXED (2026-12-05)** | [melt_pde.py](../../src/printsim/thermal/melt_pde.py), [hotend.py](../../src/printsim/thermal/hotend.py) | Replaced empirical Graetz fit with coupled 2D axisymmetric non-isothermal melt-flow PDE + 1D segmented axial metal wall conduction FVM (`melt_pde.py`); strictly monotonic with temperature & melt-zone length, capturing Cool Center plateau & CHT cure (`9.14%` holdout MAPE). | Locked down in `tests/test_hotend_flow_benchmarks.py` & `uv run printsim flow-benchmark`. |
| T3 | **FIXED (2026-12-05)** | [melt_pde.py](../../src/printsim/thermal/melt_pde.py), [hotend.py](../../src/printsim/thermal/hotend.py) | Replaced lumped pressure drop with exact non-isothermal Cross-WLF/Carreau-Yasuda radial momentum + converging-cone Trouton extensional dissipation + eccentric air-gap meniscus wetting (`7.1%` zero-fit Kattinger 2023 load-cell MAPE, `12.8%` across 39 points). | Locked down in `tests/test_hotend_flow_benchmarks.py` & `tests/test_hotend_rheology_calibration.py`. |
| T4 | **FIXED (2026-12-05)** | [filaments.py](../../src/printsim/thermal/filaments.py) | Added full Cross-WLF, solid/melt $c_p$, $\rho$, $k$, $T_{\text{wet}}$, $T_{\text{core,min}}$, $T_{\text{weld}}$, Trouton ratio, and gear-slip shear limits hydrated from PrintDB across all 6 polymers. | Locked down in `tests/test_hotend_rheology_calibration.py` & `tests/test_printdb_integration.py`. |
| T5 | **FIXED** *(was MODERATE)* | [filaments.py](../../src/printsim/thermal/filaments.py) | PA12-CF `tg_c` (was 95 °C) and TPU 95A heat-creep softening thresholds mismatched `materials.py`. | `filaments.py` now aligns `pa12_cf` `tg_c = 56.0 °C` with `materials.py` and uses polymer-specific softening/wetting thresholds hydrated from PrintDB. |
| T6 | **LIMITATION** | [hotend.py](../../src/printsim/thermal/hotend.py) | Heatbreak treats `heatbreak_length_mm` as a uniform Ti/SS tube with a lumped `0.016 W/K` parasitic block-to-sink path, omitting explicit bi-metal Cu/Ti sub-segments and moving-filament axial advection ($Pe \sim 10^3$). | Optional future refinement: add `heatbreak_throat_length_mm` + gap radiation/air conduction and filament advection $\dot m c_p dT/dz$. |
| T7 | **FIXED** *(was MODERATE)* | [hotend.py](../../src/printsim/thermal/hotend.py) | Arithmetic-mean face conductance shorted Cu↔Ti interfaces (−15% effective $R_{hb}$). | Replaced with Patankar §4.2.3 harmonic mean (`solve_1d_fvm_conduction`) using half-cell series resistance across interfaces. |
| T8 | **FIXED** *(was MODERATE)* | [printer.py](../../src/printsim/schema/printer.py) | `effective_holding_torque_nm` had initial slope `1.375` instead of `1.0` below rated current. | Linear below rated current (`T = T_h * r` for $r \le 1$) with smooth saturation above rated current (`tests/test_audit_fixes_*.py`). |
| T9 | **FIXED** *(was MODERATE)* | [printer.py](../../src/printsim/schema/printer.py) | GT2-6 linear mass `11.5 g/m` was ~39% too high vs Gates `8.3 g/m`. | Updated `BELT_CATALOG["gt2_6mm"]["linear_mass_kg_m"] = 0.0083` kg/m (110 Hz @ 150 mm → ~8.9 N). |
| T10 | **FIXED (CF tubes)** / LIMITATION (`carbon_fiber_plate`) | [materials.py](../../src/printsim/schema/materials.py) | CF gantry tube laminates are now CLT-consistent against Torayca T300/T700S/M40J datasheets: 3K 0/90 twill (`carbon_fiber_3k_twill`: E=64, G=4.6 GPa), UD-rich 80/20 0/90 (`carbon_fiber_tube` / `carbon_fiber_high_tg`: E=115, G=5.0 GPa, Tg=80/125 °C), ±45°/0° torsional high-Tg (`carbon_fiber_torsional_45`: E=87, G=15.7 GPa), and M40J HM ±45°/0° (`carbon_fiber_m40j_hm`: E=136, G=22.6 GPa, CTE=−0.5 ppm/K), with separate fiber vs. matrix shear retention near $T_g$. `carbon_fiber_plate` retains quasi-isotropic G=22 GPa for structural panels. | Locked down in `tests/test_carbon_fiber_gantry.py`. |
| T11 | **FIXED (2026-12-05)** | [filaments.py](../../src/printsim/thermal/filaments.py) | Amorphous PETG/ABS/ASA carried non-zero latent heat and room-temp $c_p$. | Amorphous polymers now use $L_f = 0$ and temperature-dependent solid/melt $c_p(T)$ in `melt_pde.py`. |
| T12 | **FIXED** | [hotend.py](../../src/printsim/thermal/hotend.py) | A transfer credited to the heatsink previously escaped the heater budget. | The block and sink share a conductance. Transient, steady-state and melt-power calculations use the same losses. |
| T13 | **FIXED for setpoints and rating** | [hotend.py](../../src/printsim/thermal/hotend.py) | The configured or filament-derived bed target and installed hotend rating now govern evaluation. | Legacy heat-up time field names remain for compatibility, and the lumped bed capacitance uses the configured bed mass and plate material. |
| T14 | **MINOR / LIMITATION** | [hotend.py](../../src/printsim/thermal/hotend.py) | Per-node ambient conductances are fixed per node rather than $hP\Delta z$, and the 1D FVM profile is diagnostic alongside the lumped cold-side balance. | Low priority: drive `cold_side_temp_c` directly from a $hP\Delta z$-scaled FVM. |
| T15 | **MINOR / LIMITATION** | [hotend.py](../../src/printsim/thermal/hotend.py) | Overhang and bridge models are uncited heuristics in CFM, with no duct exit velocity, Nu or Biot terms. | Low priority: replace with nozzle-jet Nu/Bi correlation or CFD surrogate maps. |
| T16 | **MINOR / LIMITATION** | [printer.py](../../src/printsim/schema/printer.py) vs [materials.py](../../src/printsim/schema/materials.py) | `GANTRY_BRACKET_CATALOG` retains bracket-level HDT values (`abs: 95`, `pa12_cf: 155`, `pet_cf: 182`, `ppa_cf: 196`, `pps_cf: 235`) that differ slightly from base `MATERIAL_CATALOG` HDTs (`88`, `135`, `185`, `210`, `252 °C`). | Reconcile or explicitly distinguish 0.45 MPa vs 1.8 MPa HDT test conditions. |
| T17 | **FIXED** *(was MINOR)* | [profiles.py](../../src/printsim/schema/profiles.py) | MGN rails were modeled as solid rectangles (+15–25% $I$). | Replaced with 3D Tet10 continuum FEA-calibrated grooved & pocketed rail section properties (`scripts/calibrate_all_rails_and_carriages_fea.py`, `scripts/calibrate_pocketed_rails_fea.py`). |
| T18 | **FIXED** *(was MINOR)* | [materials.py](../../src/printsim/schema/materials.py) | PMMA/PC lacked $T_g$ softening and ACM used a homogeneous modulus. | Added `acrylic_pmma` (`tg_c=105 °C`), `polycarbonate` (`tg_c=147 °C`) thermal softening, and 3A Composites `SandwichPanelSection` for `acm_dibond`. |
| T19 | **FIXED** *(was MINOR)* | [printer.py](../../src/printsim/schema/printer.py) | Early motor rotor inertia (e.g. `17HS19-2004S1` class, now `STEPPER_CATALOG` 35 motors) and uncited belt EA bases lacked datasheets. | Updated rotor inertias to datasheet values (`82 g·cm²` for 48 mm NEMA 17s; `stepperonline_17hs19_2504s`, etc.) and cited Gates 2GT/3GT Table 6 + PrintDB datasheets. |
| V1 | **VERIFIED** | [materials.py](../../src/printsim/schema/materials.py) | Metals (Al 6063-T5/6061-T6/7075-T6/MIC-6/ATP-5, 4140, 304, Ti-6Al-4V, C360, C110, tool steel): E, ν, ρ, σ_y, k, c_p and α all fall within ±3 % of MatWeb/ASM values, and G = E/2(1+ν) exactly. 5052 G = 25.9 GPa is the MatWeb-listed value (2 % below isotropic, acceptable). PMMA, PC and ACM G match the isotropic relation. | — |
| V2 | **VERIFIED** | [materials.py](../../src/printsim/schema/materials.py) | Printed polymers: ABS (E 2.1 GPa, Tg 102, α 85e-6), PA12-CF (Tg 56), PET-CF (Tg 78), PPA-CF (Tg 130), PPS-CF (Tg 98, HDT 252) all match TDS ranges. Retention is 1.0 at 25 °C, monotonic, and ≈0.39 at Tg for ABS. | — |
| V3 | **VERIFIED** | [profiles.py](../../src/printsim/schema/profiles.py) | Bredt–Batho tube J, the Roark rectangle J (≤0.2 % from the exact series) and the rod I/J are correct. Extrusion A and I values sit within ±10 % of vendor tables. They are self-consistent: 2040 ≈ 2×2020 by parallel axis (4.60 vs 4.55 cm⁴) and 3060 ≈ 2×3030 (21.56 vs 21.2). The 4040 I of 9.30 matches Bosch 40×40L (9.1). The CNC 20×20 beam (A=118 mm²) implies a 1.53 mm wall with I = 0.647 cm⁴, matching the stated 0.64 ✅. | — |
| V4 | **VERIFIED** | [hotend.py](../../src/printsim/thermal/hotend.py) | Annular area and R_hb (1013.5 K/W) match the hand calculation. The series cold-node balance is correct; the FVM first heatsink node equals the analytic $T_{cold}$ for all six filaments. The transient Euler step is stable (Δt/τ ≈ 8e-4) and the heat-up time agrees with the lumped estimate. Heater-limited flow is dimensionally correct. | — |
| V5 | **VERIFIED** | [printer.py](../../src/printsim/schema/printer.py) | The pluck-frequency formula is exact. Pitch radius $= Np/2\pi$ ✅; pole pairs $=N/4$ ✅; $k_\theta = pT$ ✅; copper loss $2I^2R$ ✅. Bed-mount stiffnesses are the right order: a Hertz Ø8 mm steel ball at 50 N gives ≈25 N/µm per contact against 32 kN/mm; 70A silicone with EA/L ≈ 67 N/mm against 48. Feet, epoxy granite (E 30 GPa, ρ 2250), UHPC/grout (40 GPa, 2350), lead shot bulk density (0.6×11340 = 6800) and silica sand (1550) are all realistic. | — |

> [!NOTE]
> Outside this audit's scope, flagged for the FEA auditor: `fea/beam3d.py` computes torsional shear stress as `T·r_eff/J`, which is the circular-section formula. Open T-slot sections need τ ≈ T·t_max/J, and closed tubes need T/(2A_m t).

---

## 3. Ground-Truth Verification Tests (Implemented in `tests/`)

All six ground-truth tests identified in the original Nov 2026 audit are now implemented and passing (`tests/test_hotend_flow_benchmarks.py`, `tests/test_hotend_rheology_calibration.py`, `tests/test_audit_fixes_*.py`, `tests/test_profile_sections_crosscheck.py`, `tests/test_motor_catalog_and_physics.py`):

1. **FVM conduction benchmark (implemented):** Patankar harmonic conductance reproduces $R_{\text{eff}} = \sum L_i/(k_iA_i)$ across multi-material interfaces.
2. **Melt flow monotonicity (implemented):** $Q_{\text{melt}}(T_p+20) > Q_{\text{melt}}(T_p)$ and $Q_{\text{melt}}$ increases with melt-zone length in `melt_pde.py` (`9.85%` overall / `9.14%` holdout MAPE across 29 benchmarks).
3. **Non-isothermal Cross-WLF / Hagen–Poiseuille pipe (implemented):** Radial momentum solver matches Newtonian Hagen–Poiseuille within `< 1%` and zero-fit Kattinger (2023) load-cell force within `7.1%` MAPE.
4. **Profile sanity (implemented):** For `shape="extrusion"`, $J/(I_y+I_z) < 0.15$; tubes match Bredt–Batho and `sectionproperties` checks.
5. **Stepper saturation (implemented):** `effective_holding_torque_nm` has slope `1.0` below rated current and equals $T_h$ at rated current.
6. **Belt tension calibration (implemented):** 110 Hz at 150 mm gives ~8.9 N for GT2-6 fiberglass (`0.0083 kg/m`).

## 4. References

Patankar, *Numerical Heat Transfer and Fluid Flow* (1980) §4.2 · Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, 7th ed., §8.4 (Graetz, Nu = 3.66) · Bird, Armstrong & Hassager, *Dynamics of Polymeric Liquids* Vol. 1 (power-law, Rabinowitsch–Mooney) · Bellini et al., *J. Manuf. Sci. Eng.* 126 (2004) · Osswald, Puentes & Kattinger, *Addit. Manuf.* 21 (2018) · Go, Schiffres, Stevens & Hart, *Addit. Manuf.* 16 (2017) · "Investigating pressure advance algorithms for filament-based melt extrusion additive manufacturing: theory, practice and simulations", *Rapid Prototyping Journal* (2019) 830–839, DOI 10.1108/RPJ-10-2018-0275 · Upstream Klipper `docs/Pressure_Advance.md` & `kin_extruder.c` · Kazmer, Colon, Peterson & Kim, *Addit. Manuf.* 46 (2021) 102106 (ABS Tait pvT) · Mackay, *J. Rheol.* 62 (2018) · Mahieux & Reifsnider, *J. Mater. Sci.* 37 (2002) · Roark's *Formulas for Stress and Strain* 8th ed. Table 10.7 · Bosch Rexroth strut profile catalog (40×40L: I = 9.1 cm⁴, I_t = 1.3 cm⁴) · MatWeb (metal/polymer constants) · HIWIN MGN rail catalog · Gates PowerGrip GT2 belt data · StepperOnline NEMA 17 datasheets.

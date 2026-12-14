# 03 — Kinematics, Belt/Stepper Drives, Component Thermal-Structural Models, Coupled LPV Mechatronics & G-code/Ballbar Simulator

**Audit scope (read-only):**
`src/printsim/kinematics/solvers.py`, `src/printsim/kinematics/collision.py`, `src/printsim/fea/components.py`, `src/printsim/fea/mechatronics.py`, `src/printsim/gcode/ballbar.py`, `src/printsim/gcode/simulator.py`, `src/printsim/gcode/parser.py`. Also the helpers they call: `StepperSpec` / `BeltSpec` / `BED_MOUNT_CATALOG` in `schema/printer.py` and `MaterialSpec.modulus_retention_at_temp` in `schema/materials.py`.

**Verification script:** `brain/…/scratch/verify_mech.py`, run with `uv run python`. Its key outputs are quoted in §6.

The shaker can replay a recorded Klipper acceleration per Hz. For a pulse-only command the motor speed follows the triangular velocity waveform, and the nonlinear belt solve uses the fundamental of the square acceleration. Static magnetic stiffness has also been checked against published torque–angle plots at two current settings. [Equations, measurements and limitations](../BELT_AND_MOTOR_STIFFNESS_REVIEW_2026-12-04.md)

---

## 1. Kinematics (`kinematics/solvers.py`)

### 1.1 Forward/inverse kinematics

| Architecture | IK | FK | Status |
|---|---|---|---|
| CoreXY | $A = x + y,\; B = x - y,\; C = z$ | $x = \tfrac12(A+B),\; y = \tfrac12(A-B)$ | Exact (round-trip error 5.7e-14 mm) |
| Cartesian | identity | identity | Exact |
| Delta (towers at 90°/210°/330°, radius $R$, arm $L$) | $z_i = z + \sqrt{L^2 - (x - t_{x,i})^2 - (y - t_{y,i})^2}$ | trilateration of 3 spheres of radius $L$, lower root | Exact (round-trip error 1.7e-13 mm) |

The delta FK uses the standard three-sphere trilateration. All three radii are equal to $L$, so $x' = d/2$ and $y' = \dfrac{i^2 + j^2}{2j} - \dfrac{i}{j}\,x'$, with $z' = \pm\sqrt{L^2 - x'^2 - y'^2}$. The code takes the lower root because the effector hangs below the carriages.

### 1.2 CoreXY force & velocity scaling
Virtual work with the belt coordinates $A, B$ gives $F_x = F_A + F_B$ and $F_y = F_A - F_B$, so

$$F_A = \tfrac12(F_x + F_y),\qquad F_B = \tfrac12(F_x - F_y),\qquad \dot A = \dot x + \dot y .$$

* **Pure X or pure Y move:** each motor carries $0.5\,F$ at speed $v$.
* **45° diagonal move:** one motor carries $F/\sqrt2 = 0.707\,F$ at speed $\sqrt2\,v$, and the other is idle.

The code correctly uses the $\sqrt2$ factor for motor RPM (`solvers.py:332`). For torque, however, it uses `share = 0.5` (`solvers.py:351`), which is the axis-aligned case. That mixes the worst-case speed with the best-case force (see finding M1). AWD shares the load over 4 motors (`share = 0.25`), which is correct.

### 1.3 Stepper electromechanics (`schema/printer.py:595-648`)

* **Rotor teeth / pole pairs (`pole_pairs`, `pole_pairs_override`, `motor_phases`):** For 2-phase hybrid steppers, $N_r = \text{steps\_per\_rev}/4$ (50 for 1.8°, 100 for 0.9°; Acarnley 2002, §2.2). For 3-phase PMSM/BLDC/AC servos (`motor_phases=3`, e.g., Leadshine ELVM4010, Delta ECMA-C20401RS/C20604RS, JMC iHSV57), `pole_pairs_override` supplies the physical magnetic pole-pair count ($p = 4\text{–}5$) so electrical speed $\omega_e = p\,\omega_m$ and inductive reactance $p\omega_m L_{\text{ph}}$ reflect the real servo rotor rather than a 50-pole-pair hybrid stepper.
* **Three-phase SVPWM bus & back-EMF (2026-12-05):** When `motor_phases=3`, the available sinusoidal peak phase voltage under Space Vector PWM is $V_{\text{ph,pk}} = V_{\text{dc}} / \sqrt{3}$ (`_effective_phase_bus_v`), and power conservation $P = T\omega_m = 3 E_{\text{ph,rms}} I_{\text{rms}}$ yields peak phase back-EMF $K_{e,\text{ph,pk}} = \frac{\sqrt{2}}{3}\frac{T}{I_{\text{rms}}}$ (`_phase_constants`, matching Delta ECMA-C20401RS's published $K_E = 17.4\text{ mV/rpm}$ within 1.7%). Copper loss generalizes to $P = m\,I_{\text{rms}}^2 R_{\text{ph}}$ ($m \in \{2, 3\}$). Two-phase steppers (`motor_phases=2`) remain bit-identical.
* **Static torque–angle curve:** $T = -T_h \sin(N_r\theta)$, so the positive restoring stiffness at fixed current is
  $$k_\theta = -\frac{\partial T}{\partial \theta}\Big|_0 = N_r\,T_h(I)\,\eta_V(\omega).$$
  Units: dimensionless × N·m/rad = N·m/rad. Verified: at equal $T_h$, the 0.9° motor gives exactly 2× the static stiffness (25 → 50 N·m/rad). At 600 rpm the ratio falls to only 1.43× because the electrical frequency $\omega_e = N_r\,\omega_m$ is doubled. That is the physically correct trend.
* **Elastic gain at the belt.** Open-loop magnetic stiffness reflects through the pulley as $k_\theta/r_p^2$, where $r_p=zp/(2\pi)$. A field-oriented position servo at rest has gain $k_0=m_{eff}\omega_v\omega_p$ per motor, with $m_{eff}=J/r_p^2 + m_{axis}/n$, $\omega_v=\min(2\pi f_v,0.45\omega_c)$, $\omega_p=2\pi f_p$ and $\omega_c=2\pi(1200\ \mathrm{Hz})$. Kinematics scales this elastic gain at operating speed by $\eta_V(\mathrm{rpm},0.98)/\eta_V(0,0.98)$. The scalar shaper approximates the magnitude of the dynamic servo impedance at the locked-belt frequency $\omega_b=\sqrt{k_{belt}/m_{axis}}$. It uses $\eta_V\,|k_0+j\omega_b m_{eff}\omega_v|/|1+j\omega_b/\omega_c|$. The coupled state-space solver represents velocity feedback and current-loop phase explicitly. [Servo tests](../../tests/test_foc_servo_loop.py)
* **Voltage roll-off:**
  $$\eta_V = \left[1 + \left(\frac{IR + k_e\omega_m}{V}\right)^2 + \left(\frac{\omega_m N_r L I}{V - IR}\right)^2\right]^{-1/2}.$$
  This is a heuristic phasor-magnitude model, and every term is in volts.
* **Copper loss:** $P = 2 I_{rms}^2 R$. This is correct for sine/cosine microstepping.
* **Which current sets the heat (`kinematics/motor_heat.py`, 2026-11-29):** open- and closed-loop stepper drivers hold the configured run current, so $I_{rms} = I_{run}$. An FOC drive commands only the quadrature current the load needs, so $I_{rms} = \min\!\big(I(T_{req,max}/0.95),\ I_{run}\big)$, where $T_{req,max}$ is the solver's per-motor worst-direction torque at `max_accel` (moving mass with reflected rotor inertia, plus friction), $0.95$ is the FOC torque utilization, and $I(T)$ inverts the current–torque curve (linear to $T_h$, then the tanh saturation). This is a conservative bound: it assumes peak-acceleration torque all the time, while real prints also cruise at friction torque. Spec-only callers (stepper mount temperature → polymer bracket $E(T)$) get the same value from one cached mass-only pre-build. On FOC versions of the 22 examples it gives 2–17 % of the open-loop heat (Monolith 80 °C presets: 11.6 W → 0.8 W per motor). Field check: zruncho measured ~25 W per motor at the wall for a TMC5160 at 2.5 A / 48 V and 3–8 W with FOC (Ouroboros, [Monolith Discord](https://discord.com/channels/1227971059764953230/1571921827071270922/1574817819961462835)). Wall power also carries PSU, driver and iron losses, which no drive type models, so the modelled copper heat sits below it. The APEX FOC bed test in the same thread (one LDO 2804, 1.15 kg, 20 000 mm/s², 2.42 A) seemed to imply half the model's torque per amp. Checked on 2026-11-29 (next bullet), it does not: the move needs 0.15–0.21 N·m, and the 1.15 kg is the driver's own estimate. The thread does not say whether 2.42 A is RMS or peak, or measured or only the current limit.
* **Torque demand:** $T_{req} = s\,F\,r_p + J\,a/r_p$, compared against the available torque $0.72\,T_h\,\eta_V(0.7\,\text{rpm}_{max})$.
* **Per-axis guideway preload & friction (`kinematics/solvers.py`, `fea/modal_damping.py`, `gcode/ballbar.py`):** `gantry.x_rail_preload`, `gantry.y_rail_preload`, and `gantry.z_rail_preload` optionally override the shared `gantry.rail_preload` default per axis (falling back to `rail_preload` when `None`). Each axis's preload drives Hertzian carriage stiffness (`hertzian_rail_carriage_stiffness`), Stribeck rolling/breakaway drag in the ballbar solver, Coulomb friction damping in modal resonance & belt-drive time-domain simulations (`axis_guideway_friction_n` = $S_{\text{seal}} + \mu(W + f_{\text{pre}} C_{\text{dyn}})$), and per-axis linear drag in `evaluate_kinematics` (`f_belt_drag + rail_friction_{x,y}_n`, reported as `rail_friction_x_n` / `rail_friction_y_n`).
* **Available torque vs measured curves (2026-11-29, `tests/test_stepper_torque_datasheets.py`):** `stepper_available_torque_nm` was compared with 30 manufacturer torque-speed curves of 16 windings. They are the 10 PrintDB `torque_speed` CSVs (LDO, Kraken, Leadshine, MOONS', StepperOnline; 12–60 V) plus Nanotec ST4118/SC4118 tables at 24/48 V to 7000 rpm (PrintDB `nanotec-st4118l3004-a`, `nanotec-st4118l1804-a`, `nanotec-sc4118l1804-eno05k`; write-up in PrintDB `references/electromechanical/stepper-torque-bemf` §5).
  - *Torque per amp:* sine-drive curves read $1.00 \pm 0.03\,T_h$ at rated current at low speed. Full-step chopper pull-out reads 0.66–0.85 $T_h$, the full-step limit $T_h\cos 45^\circ = 0.707\,T_h$. So $K_t = T_h/(\sqrt2 I_{rated})$ holds to about ±10 %, and the open-loop 0.72 factor is that full-step pull-out factor.
  - *Model ÷ measured:* below the in-phase corner, FOC has a median of 1.00 (p10–p90 0.92–1.11) and open-loop 0.75–0.94. In the knee just past the corner, FOC has a median of 1.05 and a maximum of 1.19.
  - *Above the corner:* the in-phase limit reaches zero at $k_e\omega = V$. Measured dyno curves instead keep 30–45 % of $T_h$, falling as $\approx K_t V/(N_r\,\omega\,L)$, because a chopper drive field-weakens on its own. The kinematic velocity-limit calculation omits that tail. The detailed CoreXY simulation can sustain torque there when the load angle permits voltage-limited field weakening. Applying it would put open-loop top speed 2–5× above today's value and above FOC (Trident at 24 V: 1905 vs 656 mm/s). FOC users (APEX, Ouroboros) report the reverse on the same motor and voltage: printers lose sync near the dyno limit. So the cut-off stays as the practical open-loop ceiling.
  - *Iron/eddy drag:* fitting a Sato-shaped drag $k N^{0.44}$ (Oriental Motor, 2009) to every curve that reaches 3000+ rpm gives −0.04 to +0.003 N·m at 2550 rpm. That is negligible against 0.3–0.5 N·m, so no drag term is added.

**Detailed open-loop CoreXY motion.** For electrical load angle $\delta=p(\theta_{cmd}-\theta_{rot})$ the magnetic torque is $T_h(I)\sin\delta$. At fixed current the tangent is $pT_h(I)\cos\delta$. At 80% of the available torque it falls to 60% of the unloaded tangent on the stable branch. The simulator selects the largest feasible fraction $\alpha\in[0,1]$ of the peak current command from

$$\left\|\alpha I_{pk}(R,\,p\omega_{cmd}L) + K_e\omega_{rot}(\sin\delta,\,\cos\delta)\right\|\leq 0.90 V_{bus}.$$

The winding drop follows command speed and the back EMF follows rotor speed. Both speeds are signed. Current magnitude is quasi-steady and the torque law retains the motor's current saturation above rating. The detailed simulation keeps viscous damping separate. In the scalar shaper, `kinematics.shaper_axis_rms_velocity_mm_s` selects an explicit pure-axis operating speed when known. Omitted values retain the nominal operating-speed proxy used in the benchmarks. The Delta reduction projects each tower's stiffness at its own speed onto the driven axis. [Microchip winding equations](https://ww1.microchip.com/downloads/en/AppNotes/00002520A.pdf#page=8) · [Analog Devices on electrical load angle](https://www.analog.com/en/resources/app-notes/an-002.html)

### 1.4 Belt drive train (series springs)

A single-drive Cartesian carriage transmits force along two paths to the drive pulley. At distance x along a pulley spacing D, the near path spans x and the far path spans 2D − x, including the free idler and its return. In the cord-only limit the axis spring is EA[1/x + 1/(2D − x)]. At midtravel this gives 8EA/(3D). An opposing driven pulley terminates the far path at D − x. Each independent Cartesian axis uses its own material, mass per length and operating tension in the shaker. A CoreXY time-domain tension override changes the cord law, tooth engagement, idler supports and return path together at the specified operating tension. [Gates sizing guide, step 10](https://www.gates.com/content/dam/documents-library/installation-guides/BeltSizingGuide.pdf#page=7)


Sag adds $(\mu g)^2\sum_i L_i^3(1-u_{zi}^2)/(12T^3)$ m/N over the free spans supported between pulleys, where $u_{zi}$ is the unit tangent's vertical component. The tooth mesh receives the local tangent $EA(T)$ over one pitch. The nonlinear CoreXY shaker integrates axial cord and pulley-departure compliance on each of four signed active branches. Mesh, sag and supports supply the residual series compliance at preload. The longest active free span supplies the transverse mode with the corresponding transverse gravity component. Special cases with parallel whip springs or fault-reduced stiffness use the existing condensed shaker. [Geometry tests and finite differences](../../tests/test_drive_stiffness_models.py) · [Published curves and recorded sweeps](../BELT_AND_MOTOR_STIFFNESS_REVIEW_2026-12-04.md)

$$\frac1{k_{drive}} = \frac1{k_{cord}} + \frac1{k_{mesh}} + \frac1{k_{idler}} + \frac1{n\,k_\theta/r_p^2} + \frac1{k_{struct}}$$

* **Structure between the belt pulleys, $k_{struct}$ (CoreXY; `fea/drive_frame_path.py`, `kinematics/solvers.py::compute_drive_structure_stiffness_n_per_m`):** a branch $b$ is a string from the carriage clamp over its idlers to its drive pulley. A tension change $\Delta T_b$ pulls each node toward its neighbours, $\Delta T_b\,(\hat u_{in} + \hat u_{out})$ at an idler and $\Delta T_b\,\hat u$ at the clamp and the drive pulley; the force set of a branch sums to zero in force and moment. For a unit force on the carriage along an axis the branches take
  $$\Delta T_b = \frac{s_b\,k_b}{\sum_c k_c\,s_c^2},$$
  with $s_b$ the branch's elongation per unit carriage travel from the path geometry ($\pm 1$ on a CoreXY; clamps move in X and Y, XY-joint idlers in Y only) and $k_b$ its cord + mesh + idler stiffness. With $f = \sum_b \Delta T_b\,g_b$ the nodal load vector (rigid arm, force and $r \times F$, onto `pulley_*`, the nearer XY-joint port, and the carriage block), the structure deforms by $u = K^{-1} f$ and by reciprocity the carriage moves an extra $f \cdot u$:
  $$\frac1{k_{struct}} = f^T K^{-1} f = \Delta T^T G\,\Delta T, \qquad G_{bc} = g_b^T K^{-1} g_c.$$
  $K$ is the assembled FE model, so the CAD corner motor mounts and idler brackets (Craig–Bampton superelements between `g_*` and `pulley_*`), the frame members and panels between the corners, the XY joints, the X beam and the Y-rail travel lock are all in it once; no lumped bracket term is added. $G$ (4×4) is computed once per assembly on the shared `GlobalSystem` LU. Without CAD corner stations the loads go on the frame corners `g_*` and the lumped material bracket term is added in series. Bedslinger and delta keep the lumped material bracket term (their FE models have no pulley nodes). A bracket override scales $k_{struct}$ by the override's ratio to the default bracket stiffness. The former unsourced 8 / 12 MN/m ceiling in series is gone.
  * Verified: belt span offset $e$ from a 2020 bar, $1/k = L/EA + e^2 L/EI$ to $10^{-9}$; removing a frame member lowers $k_{struct}$; the load set is self-equilibrated (`tests/test_drive_frame_path.py`).
  * What it holds (strain-energy split, `voron_monolith_awd`): X 15.1 MN/m, of which the side Y extrusions under the eccentric corner loads 43 %, X beam 12 %, rear gantry bar 11 %, panels 6 %, front corner mounts 10 %; Y 8.8 MN/m, Y extrusions 32 %, X beam 31 %, XY joints 14 %, carriage bearings and lock 9 %.
  * Not counted: the cross term with the structural compliance $c_{struct}$ of the modal solve. $c_{struct}$ holds the toolhead force at the Y-rail travel lock; the real carriage is held by the belt, so the exact structure compliance is $(f_I + f)^T K^{-1} (f_I + f) = c_{struct} + f^T K^{-1} f + 2 f_I^T K^{-1} f$. The cross term is negative and larger than $f^T K^{-1} f$ on every example (Monolith AWD X / Y $-0.16$ / $-0.35$ µm/N against $+0.07$ / $+0.11$): it removes the gantry path from the XY joints to the lock and the lock's moment arms that $c_{struct}$ carries. Applied, it moves the shaper benchmark from 8.60 % to 9.72 % (mean signed error $-0.3$ % to $+2.7$ %), so other fitted terms would have to be revisited with it; it is left out and listed as open.

* **Cord with crimp and Ernst (1965) catenary sag:**
  $$\frac1{EA_{eff}} = \frac1{EA\,(1 - 0.32\,e^{-T_0/15})} + \frac{(\mu g L)^2}{12\,T_0^3}.$$
  Units check: N⁻¹ = (N/m · m)² / N³. ✓
* **Gerbert (1972) tooth-mesh ladder:** the chain recursion gives $\cosh\lambda = 1 + \dfrac{k_t w\,p}{2\,EA}$ and
  $$K = k_t w\,\frac{\tanh(\lambda z_e)}{\tanh\lambda}.$$
  This equals the continuum shear-lag limit $\sqrt{k' EA}\,\tanh(\beta L)$ for $\lambda \ll 1$ (here $\lambda \approx 0.08$). ✓
* **Idler shaft:** $48EI/L^3$ for double shear and $3EI/L^3$ for single shear, in series with a polymer root term. The hub load is $F = 2T_0\sin(\theta/2)$.
* **Bearings:** Harris/Palmgren $\delta_r = 4.4\times10^{-4}\,Q_{max}^{2/3}/D^{1/3}$ mm, with $Q_{max} = 5F_r/Z$ (Stribeck) and tangent stiffness $k = 1.5\,F/\delta$. ✓
* **Slip check:** slack-side tension $T_0 - F/2$ is compared with a threshold. Algebraically this is a ratio test, $T_t/T_s > e^{\mu\theta}(1 + 0.45 z_e) - 1$. In other words, Euler–Eytelwein with an empirical tooth-engagement multiplier.
* **VFA band:** $v_{VFA} = p \cdot f_{drive}$, i.e. the speed at which the tooth-passing frequency $v/p$ equals the drive resonance $\sqrt{k_{drive}/m}/2\pi$. Units: mm × Hz = mm/s. ✓ The band is ±15%.

---

### Sampled feedback experiments

The [research campaign](../firmware_research.md) uses the [sampled drive equations](firmware_drive.md) and [span force model](firmware_mechanics.md) with the same compiled board boundary. Position and current observations reach the controller through the simulated register reads. [Host prediction](../firmware_control.md) uses the shaped plan. [Print scoring](../firmware_print.md) consumes the completed path without feeding simulated errors back into the captured plan.

The [matched experiments](../firmware_research.md#five-parallel-studies) hold pulses and the simulated machine fixed while switching table settings. Timing fits are computed from full archived samples after the run.

The [friction and extrusion comparison](../firmware_research.md#friction-and-extrusion) varies only rail drag in two extra machine cases. It measures the effect of filament timing separately by keeping the simulated XY trace fixed.

In the [adaptive drag study](../firmware_control.md#adaptive-rail-drag), the measured CoreXY forces follow the sum and difference of the two belt current sums. Four rotor inertias contribute to the reflected mass of each Cartesian axis.

The [payload controls](../firmware_research.md#acceleration-and-payload-campaign) vary XY mass at fixed spring and viscous damping constants. Both locked frequency and damping ratio scale with the inverse square root of mass.

The [motion study](../firmware_control.md#joint-belt-preview) holds each feedforward value across four position substeps. The estimator can reduce withdrawal near a planned deceleration, turn or stop.

At reversals, the [contour predictor](../firmware_control.md#contour-constrained-goal) restores part of the tangential tip gap before joint velocity inversion.

The [load-change measurements](../firmware_research.md#rapid-withdrawal-after-a-load-change) distinguish the controller’s scale from velocity offsets applied after the board queue and interpolation.

### Paired CoreXY feedback

The [paired firmware lab](../KLIPPER_KALICO_SIL_AGENT_GUIDE.md#paired-kalico-firmware-lab) uses `src/printsim/sil/corexy_feedback.py`. Motor order is A leader, A follower, B leader, B follower. At either end $j$, $u_{x,j}=(A_j+B_j)/2$ and $u_{y,j}=(A_j-B_j)/2$ with rotor travel measured in metres at pulley radius $r$. Each rotor contributes reflected mass $J/r^2$. With axis mass $m$, locked-rotor frequency $f$ and damping ratio $\zeta$, the two ends each receive half of $K=m(2\pi f)^2$ and $C=2\zeta m(2\pi f)$. End extension is $u_j-x$. Conjugate force mapping preserves virtual work. Axis friction is $F_d\tanh(v/v_0)$.

The model advances at event times with substeps of at most 40 µs. A midpoint solve couples rotor and load velocities to the interval mean q-axis current. With held voltage $V$ and midpoint speed $v$, the winding satisfies $L\dot i=V-Ri-(K_t/r)v$. The analytic RL integral supplies both torque work and copper loss. The controller uses quantized encoder position, ideal velocity and proportional position/velocity gains, with a limited feedback request followed by a signed torque offset. A bus voltage clamp limits the applied voltage. Actual backdriven overcurrent stays visible.

Mechanical storage is checked against motor and external work minus damping and friction. Magnetic storage is checked against electrical input minus copper loss and motor work. Tests in `tests/test_corexy_feedback.py` cover virtual work, directional symmetry, analytic responses, backdrive, energy balance and timestep convergence. These are consistency checks. The model omits the full d/q inverter, switching ripple, temperature, frame modes, backlash and sensor noise.

### Advanced paired motor and frame model

The advanced option replaces the reduced q-axis response with `sil/dq_feedback.py` and `sil/flexible_frame.py`. Each non-salient two-phase rotor uses peak vector currents with $L_d=L_q=L$, $\omega_e=pv/r$, $k=K_t/r$. With rotor tangential velocity $v$, the winding equations are

$$
L\dot i_d=v_d-R(T)i_d+\omega_e L i_q,
\qquad
L\dot i_q=v_q-R(T)i_q-\omega_e L i_d-kv,
\qquad
F=k i_q.
$$

The skew terms exchange energy between the axes with zero net work. The solver freezes speed for those terms and winding resistance for each substep. It uses midpoint rotor speed for back EMF and midpoint current for torque, so energy conversion is reciprocal. A current feedback model uses the existing 1200 Hz design gain with a timestep cap and compensates the present phase drop and back EMF. It limits requested current and voltage by vector magnitude. Backdriven current remains observable. Peak and limit counters use every internal substep. The virtual board reads quantized encoder positions, torque requests and packed measured d/q currents. Host field weakening reserves vector headroom before FF generation and sends Kalico's own velocity ramp parameters.

For projected frame share $s$ and locked-rotor stiffness $K$, the frame spring $K_f=K/s$ and two spans totaling $K_b=K/(1-s)$ give the original static compliance in series. The effective modal mass is $K_f/(2\pi f_f)^2$. Damping follows the estimated frame damping ratio and the original span damping ratio. Span and rail motion use $q-f$ for nozzle position $q$ and frame displacement $f$. The frame receives the opposite axis reaction. A zero share gives rigid support. The midpoint solve includes all four motor drags, nonlinear rail friction and both axis reactions. Separate X/Y projections share the mode frequency without assuming an unmeasured phase.

Winding and case heat capacities and resistances use the spec-scaled `SoakMotorParams` thermal network. Each motor updates $R(T)=R_{25}(1+\alpha(T-25))$. Heating uses $R(T)(i_d^2+i_q^2)$. Heat passes from winding to case and case to ambient. For repeated closed jobs, `sil/firmware_duty.py` re-evaluates the controller each minute and uses a matrix exponential for the resulting two-node affine system at fixed mean-square current between replays. The solver checks heat storage plus rejected heat against copper input. This is a duty estimate, with fresh controller state at each checkpoint.

Checks in `test_dq_feedback.py`, `test_flexible_frame.py` and `test_firmware_duty.py` include standstill and rotation, passive cooling, static compliance, a dense midpoint reference, vector limiting, winding equilibria, work conservation and timestep convergence. The default fixed DC bus, ideal phase alignment, copper-only loss, inferred modal mass and simplified sensing limit physical interpretation.

### Shared DC link and contour metrology

`sil/firmware_supply.py` is opt-in. At the start of each d/q substep all four drives see $0.92 V$ available for modulation. At the end the link receives the sum of signed mean terminal powers $P$ across the four motors. Simultaneous generating and motoring loads cancel before the source or brake responds. For step duration $h$ the capacitor balance is

$$
\tfrac12 C(V_1^2-V_0^2)=h V_1 I_s - hP - E_b,\qquad
I_s=\min(I_{max},\max(0,(V_n-V_1)/R_s)).
$$

The source is implicit and cannot absorb current. A resistor chopper can turn on partway through the step. Above threshold it dissipates $V^2/R_b$ and integrates capacitor energy at constant net drive power. At threshold it can modulate to hold voltage when the available dissipation suffices. The solver rejects an infeasible positive-voltage operating point. The signed residual adds load and brake energy to capacitor change, subtracts regeneration and delivered source work, and is checked on each run. Nominal source voltage follows the voltage perturbation for the case. Switching ripple, converter and cable losses beyond the prescribed source impedance, source shutdown, inductance and resistor heat are outside the link model. The 0.10 Ω and 10 A defaults are assumptions. The 4,700 µF default follows the existing soak fixture.

`sil/firmware_observer.py` linearly samples existing solver boundaries at 8 kHz. The plan comes from the captured unshaped Kalico XY trajectory and both histories end at the final live pre-IRQ sample. For actual and reference polylines $A,R$, the departure at vertex $i$ is $\min_{|t-t_i|\le15\,\mathrm{ms}} \|A_i-R(t)\|$. Miss swaps the polylines. `sil/firmware_metrology.py` clips segments to that time window, then projects onto each segment. Contour error is the pointwise maximum of the two distances. Peak and RMS use these sampled maxima. P95 pools the two directional errors, weighting each vertex by half the lengths of its adjacent segments. The residual ring is the maximum actual radius about the final hold’s mean after a full stationary reference window, requiring another window of observations. It excludes constant endpoint bias. Missing holds produce no ring metric.

These are sampled vertex-to-polyline estimates. Nearby crossings inside the window can match, and longer delays count toward the metric. Analytic delay, rounded-corner, independent scalar projection and constant-power charge/discharge cases are covered in `test_firmware_metrology.py` and `test_firmware_supply.py`. `test_firmware_precision.py` checks both board event hashes and every shared controller sample for identical physics with passive observation on and off.

## 2. Component thermal-structural models (`fea/components.py`)

| Model | Governing equation | Units check | Status |
|---|---|---|---|
| Hertz ball–raceway (Johnson 1985 §4.2, Harris & Kotzalas 2006) | $\delta = \left(\dfrac{9Q^2}{16 R_e E^{*2}}\right)^{1/3} F_2(f)$, so $k_n = \dfrac{3}{2}\dfrac{Q^{1/3}}{c}$, with $E^* = \dfrac{E}{2(1-\nu^2)}$, $R_e = d_b\sqrt{\dfrac{f}{2(2f-1)}} = d_b\sqrt{5.25}$ and exact elliptic-integral factor $F_2(0.525) = 0.890607$; radial stiffness $k = 0.25\,n_{\text{rows}} n_b k_n$ (`0.50` for 2-row MGN, `1.00` for 4-row HG) in series with 3D Tet10 steel saddle | m = (N²/(m·Pa²))^{1/3} ✓ | ✓ (matches HIWIN MG Table 3.77 within 5.2% MAPE and HG Table 3.5) |
| Carriage moments | $k_{rx} = k_{zz}\,r_y^2$ with HIWIN Table 3.76 $r_y = M_{0X}/C_0$, and $k_{ry} = k_{zz}\,L_1^2/12$ in series with Tet10 saddle | N·m/rad ✓ | ✓ |
| Newmark (1951) / Eurocode 5 γ-method | $\gamma = \left[1 + \dfrac{\pi^2\,EA^*\,s}{L^2 k_s}\right]^{-1}$, with $EA^* = (1/EA_1 + 1/EA_2)^{-1}$ | dimensionless ✓ | ✓ (two-member Girhammar variant) |
| Timoshenko (1925) bimetal, generalized | $\kappa = \dfrac{\Delta\alpha\,\Delta T\,c}{c^2 + (\sum EI)(1/E_1A_1 + 1/E_2A_2)}$, and bow $= \gamma\,\kappa L^2/8$ | 1/m ✓ | ✓ |
| Rail + backer, 3 layers | 2×2 compatibility system for $(P_r, P_k)$, then $\kappa = (P_r c_r - P_k c_k)/\sum EI$ (`components.py:447-457`) | ✓ | ✓ (the matrix is symmetric and the signs are consistent with a backer on the opposite face) |
| Bed through-thickness gradient | $\Delta T = q t/k$, $\kappa = \alpha\Delta T/t$, so $w = \dfrac{L^2 \alpha q}{8k}$ with $q = h_{eff}(T_{bed} - T_{ch})$ | m ✓ (thickness cancels) | ✓ |
| Taco elastica | $\Delta = \dfrac{\pi^2 w^2}{4L}$ (half-sine), so $w = \dfrac{2}{\pi}\sqrt{L\Delta}$ | m ✓ | Equation ✓; the restraint coupling has a units problem (M4) |
| Z drift | $\delta_z = (\alpha_{frame} - \alpha_{drive})\,H\,\Delta T$ | m ✓ | ✓ |
| Mahieux–Reifsnider $E(T)$ (`materials.py:51-73`) | $E/E_{25} = \dfrac{(1 - e_r)\exp[-(T_K/T_{ref})^m] + e_r}{(\cdot)_{25°C}}$ | dimensionless ✓ | ✓ (Kelvin ratio, normalized to 1 at 25 °C) |
| "Iwan" joint damping | lookup table of $\Delta\zeta$ per joint type | — | Limitation: no Iwan element is implemented |

---

## 3. Coupled LPV electromechanical model (`fea/mechatronics.py`)

**Coordinates:** $q = [q_{fx}, q_{fy}, q_{m,1..N}, q_{cx}, q_{cy}]$ (all in m).

**Equations of motion:**
$$M\ddot q + C\dot q + Kq = F_{cmd}\,u,\qquad K = K_f + K_{em} + E^T\operatorname{diag}(k_b)\,E,\qquad E = [-T,\; -I,\; +T].$$

**Belt mapping $T$ (motor-space → Cartesian):**
* CoreXY 2WD: $T = \begin{bmatrix}1 & 1\\ 1 & -1\end{bmatrix}$.
* AWD: each row duplicated.
* Delta: the Jacobian $\partial z_i/\partial(x,y) = -(x - t_{x,i})/\sqrt{L^2 - d_i^2}$.

**Cartesian belt stiffness:**
$$K_{cart} = \begin{bmatrix}k_A + k_B & k_A - k_B\\ k_A - k_B & k_A + k_B\end{bmatrix}.$$
The off-diagonal term $k_A - k_B$ is the physical source of the CoreXY X–Y cross-coupling when the carriage is off-centre. ✓

For an independent Cartesian axis, each installed actuator contributes one row to T along its axis direction. A rotary actuator contributes J/r² of inertia and kθ/r² of stiffness. A direct linear mover contributes its translating mass and specified closed-loop stiffness. The servo acts on the displacement between mover and stator, with equal and opposite forces on the mover and frame. The assembly already includes mover mass, so the solver partitions it between actuator and payload coordinates exactly once. The reduced axis model divides the belt and mounting stiffness equally among parallel actuators. Individual off-center motor loads and a linear mover’s controller damping require additional data. A mixed drive applies rotary current-loop dynamics only to the rotary coordinates. [Analytical regression cases](../../tests/test_drive_stiffness_models.py)

**State space:**
$$A = \begin{bmatrix}0 & I\\ -M^{-1}K & -M^{-1}C\end{bmatrix}\ [\text{s}^{-2}, \text{s}^{-1}],\qquad B = \begin{bmatrix}0\\ M^{-1}k_{em}T\end{bmatrix}\ [\text{s}^{-2}],\qquad C = \text{carriage position selector},\qquad D = 0.$$

* Units: input $u$ (m) → output (m).
* The DC gain is $-CA^{-1}B = I$ at every grid point and for every architecture (verified, §6). ✓
* Every $\operatorname{Re}\lambda < 0$ for the open-loop stepper and for FOC+notch at the centre and at the corners. ✓

**Open-loop stepper electrical damping (Acarnley 2002, Leenhouts 1991):**
$$b_{rot} = 2(0.055)\sqrt{k_\theta J} + 0.4\,\frac{k_e^2}{R}\,\frac{1 - x^2}{(1 + x^2)^2}\,(1 - \eta_V^2) - 0.14\,N_r T_h\,\tau_e\,\frac{x}{1 + x^2}\,(1 - \eta_V^2),\qquad x = N_r\,\omega_m\,\tau_e.$$
The terms change sign and peak at $x \approx 1$, which reproduces the mid-band negative damping qualitatively. The coefficients 0.4, 0.14 and 0.055 are fitted rather than derived. Units: (N·m/A)²/Ω = N·m·s/rad ✓.

**FOC servo (since 2026-11-30, finding M8 / audit B-29):** the TMC4671 cascade is closed around each rotor (`close_foc_servo_loop`). The torque command is
$$\tau_i = k_i(r_i - q_{m,i}) - b_i\,\dot q_{m,i},\qquad b_i = m_{\text{eff}}\,\omega_v,\quad k_i = b_i\,\omega_p,$$
the velocity P sized on rotor + load inertia as the driver's auto-tune sizes it (andrewmcgr/tmc-4671 `_calc_velocity_pid`: $\omega_{bw}(J_m + J_L)/(n_p k_t)$). $\tau_i$ passes the `BIQUAD_T` notch when set, then the current loop, a first-order lag $\omega_c/(s + \omega_c)$, whose output is the rotor force: 1 controller state per motor, 3 with the notch. No integrator, as in Kalico's simulator and on the Follower during AWD sync. Every filter has unit DC gain, so the DC gain stays $I$.
* Rigid belt, ideal current loop: $\omega_n = \sqrt{\omega_v\omega_p}$, $\zeta = \tfrac12\sqrt{\omega_v/\omega_p}$ (1.1 at 120 / 25 Hz). ✓ (`tests/test_foc_servo_loop.py`)
* The belt mode sees the velocity gain as a damper on the rotor in series with the belt. Massless rotor: $s^2 + (k_b/b)s + k_b/m = 0$, so $\zeta = \sqrt{k_b m}/(2b)$. ✓ Above the optimum a stiffer velocity loop holds the rotor tighter and the belt mode falls back to the belt's own damping.
* Defaults: $f_v$ = 450 Hz and $f_c$ = 1200 Hz (the driver's `velocity_bandwidth` / `current_bandwidth` defaults), $f_p$ = 25 Hz (Kalico's simulator; the driver's default is 100 Hz). Kalico's simulator uses a fixed velocity P of 16 LSB/rpm, 1055 N·s/m per Ouroboros motor, an equivalent 370 Hz on its 0.5 kg plant and 530 Hz on the Monolith. Reproduced: 118 Hz / ζ 0.142 (with its 1200 Hz torque LPF 115.5 / 0.135; Kalico reports about 114 Hz / 0.13).
* The former default, 120 Hz, gave a velocity gain a third of Kalico's: close to the optimum damper for the belt mode, ζ 0.28-0.45 on the FOC AWD examples. A Klipper resonance test would have found no resonance there.

**Biquad notch:**
$$H(s) = \frac{s^2 + 2\zeta_z\omega_n s + \omega_n^2}{s^2 + 2\zeta_p\omega_n s + \omega_n^2}.$$
The realization $(a, b, c, d)$ at `mechatronics.py:489-492` reproduces $H(s)$ exactly, and the input-cascade formulas (`500-503`) are correct. ✓

**The notch sits inside the velocity loop.** Cascading it on the position command (until 2026-11-30) made it a feed-forward prefilter that cut the nozzle response at the notch (finding M8). The real `BIQUAD_T` filter sits on the torque target inside the velocity loop and is a loop-stability device: in Kalico's firmware-in-the-loop simulator it gave no corner-error benefit, roughly halved belt-mode damping (0.13 to 0.07) and lowered the coupled mode about 7%. The closed servo loop carries that cost: on Kalico's plant the belt mode splits to 103 Hz / ζ 0.084 and 121 Hz / 0.064; on the 2WD Monolith-style FOC build with the notch at its Y peak, 74.4 Hz / 0.107 becomes 63.5 Hz / 0.055. `notch_filter_hz` still does not change the recommended acceleration. See [02 §4.3](02_modal_adjoint_shaper.md).

**Workspace FRF map:** 5×5 grid over $(u, v) \in [0.05, 0.95]^2$.
* Belt stiffness varies with position in an exact geometric way. The loop lengths are constant ($l_1 + l_2 = 2(w + d)$). ✓
* The structural frequency, by contrast, is modulated by empirical factors (0.22 / 0.14 / 0.08).
* **The X and Y grids follow one mode each (since 2026-11-30, `_track_workspace_modes`).** At the bed centre the X (Y) mode is the underdamped mode with the largest corner-ringing weight $|R|/(\zeta\,\omega_n^3)$ of the nozzle X (Y) receptance, as `build_coupled_state_space` reports it. That eigenpair is carried to every grid point by continuation along the straight matrix path $A(t) = (1-t)A_i + tA_j$ between neighbouring points ($A(1) = A_j$, so each value is one of $A_j$'s own eigenvalues). At each step it takes the eigenpair whose mode shape (displacement half of the state eigenvector) matches best by MAC $= |\phi_a^H\phi_b|^2 / (|\phi_a|^2|\phi_b|^2)$, less the relative eigenvalue distance. It tries the whole leg first, and the step halves (down to 1/256 of a leg) while the best MAC is below 0.9 or the runner-up is within 0.1.
  * Previously each grid point re-picked the largest-weight mode on its own. With FOC on AWD CoreXY, the stiff, heavily damped servos ($\zeta \approx 0.4$–$0.7$) let motor-differential modes (motor pairs moving against each other, no nozzle motion at the centre) share the Y ringing weight off-centre. The pick then hopped between two distinct, continuous branches that pass each other in $|\lambda|$ at different damping (`corexy_awd_300`, front row: 113 / 122 / **153** / 122 / 113 Hz). Maps of mirror-symmetric gantries came out up to 46 % left/right asymmetric, and false "> 12 % corner drop" warnings fired.
  * The walk is mirror-symmetric about the centre: the centre column then every row outward, and the transpose. Each axis keeps the walk with the smaller largest neighbour step. That matters only where two damped modes coalesce inside the bed (an exceptional point: going round it swaps the two branches, so no single continuous mode exists there). On `voron_monolith_awd` with FOC one sits at $(u, v) \approx (0.44, 0.055)$, where the two Y eigenvalues come within 5.9 Hz. The column walk confines its cut to the front-edge strip: a 10 % step between the front-row centre point (141 Hz) and its neighbours (155 Hz).
  * An axis whose centre mode is degenerate keeps the point-by-point pick, because its shape, and so its identity, is not unique. Example: a delta's X/Y pair under 3-fold symmetry, whose principal directions rotate with position. So does a followed mode that stops oscillating ($\operatorname{Im}\lambda \le 1$ rad/s), which is re-picked by weight.
  * Effect (5×5, `evaluate_printer` defaults, `drive_type: foc_servo`; every open-loop and closed-loop stepper map, every 2WD and Cartesian map and every delta map is bit-identical):

    | Example | Y spread $\frac{f_{\max}-f_{\min}}{f_{\max}+f_{\min}}$ (before → after) | Corner drop % (before → after) |
    |---|---|---|
    | `corexy_awd_300` | ±15.5 % → ±11.9 % | 13.7 → 0 |
    | `cw_fixed_gantry_300` | ±22.1 % → ±8.9 % | 23.8 → 0 |
    | `monolith_sheet_metal_v2` | ±20.1 % → ±9.2 % | 20.1 → 0 |
    | `doomcube_4040` (X) | ±16.8 % → ±10.8 % | unchanged |
    | `voron_monolith_awd` | ±12.3 % → ±13.7 % | 12.1 → 0 |

    The followed Y mode is lowest at the centre and rises toward the edges, steepest at the left/right edges. On the Monolith it goes from 122 Hz to about 153–161 Hz down the whole edge column.
  * Not modelled: off-centre on FOC AWD, the heavily damped motor-differential mode carries most of the Y ringing weight. At the Monolith's corners it sits at 107 Hz, $\zeta$ 0.69, with weight 7.9 against 1.9 for the followed mode. The map follows the belt mode, which is what a belt-frequency map or a bed spread measures, so that second mode's share is not in the map.
  * **Resolved by the closed servo loop (audit B-29).** At the driver's 450 Hz velocity loop the FOC AWD Y belt mode is at $\zeta$ 0.11, the maps spread ±4.1–4.2 % (Monolith ±13.7 → ±4.2 %), the per-point pick no longer hops, and the Monolith's exceptional point is gone (13×13 largest step 2.4 %, front row 108.6–109.2 Hz). The table above and the bullets below describe the 120 Hz fixed-impedance model.
  * **The FOC numbers rested on an overdamped servo model.** The fixed servo impedance ($b = m\,\omega_v$, $k = m\,\omega_v\omega_p$) has $\zeta = \tfrac12\sqrt{\omega_v/\omega_p} = 1.1$ at the default 120 / 25 Hz bandwidths. It gives the centre Y belt mode $\zeta$ 0.40 (AWD and 2WD), against 0.02–0.03 on open-loop steppers and about 0.13 in Kalico's firmware-in-the-loop simulator (audit B-24). That damping is what lets the motor-differential modes take part.
    * A Klipper resonance test on the modelled FOC Monolith would find no resonance: the measured-acceleration spectrum $|H_{yy}(f)|\,f$ has only a broad hump at 76–90 Hz (2.5× its 15 Hz level; open-loop: a peak 135–150× at the modal frequency, within 0.5 %).
    * A rotor-held belt estimate (belt branch stiffness 1.00 → 1.25 from centre to corner, belt 66 % of the Y compliance) gives about ±4.4 %.
    * So the FOC AWD workspace spread (±13.7 % on the Monolith) is a property of this servo model, not a measured or simulated belt spread. The servo model is the open item (M8, audit B-28).
    * The exceptional point does not inflate it. The extremes are the centre (122.0 Hz) and the right edge at $v = 0.725$ (160.8 Hz). Leaving out the two edge-centre points beside the exceptional point still gives ±13.72 %. The extra spread over the rotor-held ±4.4 % is the servo-damped belt mode mixing with the motor-differential mode toward the left/right edges.
  * Verified by `tests/test_workspace_mode_tracking.py`:
    * closed form: two uncoupled damped oscillators that swap frequency order are each followed to their exact eigenvalue;
    * 13×13 FOC AWD maps: largest neighbour step ≤ 12 % (the old pick 25–49 %), mirror asymmetry ≤ 0.5 %, centre equal to the single-point model;
    * unchanged maps where one mode owns each axis.
  * Cost per 5×5 map: +2–3 ms where nothing hops (`corexy_voron_style` 21.9 → 24.1 ms), +6 ms on `corexy_awd_300` with FOC, and +24 ms on the Monolith with FOC, whose steps are subdivided near the exceptional point (28.9 → 52.8 ms).

**Unified belt & structural damping parity (`mechatronics.py`, 2026-12-05):**
* **Belt damping source:** Replaced legacy `components.belt_damping_ratio()` with `modal_damping.belt_damping_breakdown()` (costello tension-dependent cord + elastomer + idler shaft MSE).
* **Zero-drag SPD belt damping matrix:** Replaced the single axis-averaged `omega_drive_ref` with exact per-axis coupled belt mode frequencies (`_coupled_belt_mode_omega`) and an energy-normalized polar factor $Q = K_b^{1/2} T_{\text{cart}} K_{\text{cart}}^{-1/2}$, yielding $C_{\text{belt}} = E_{\text{belt}}^T D_{\text{belt}} E_{\text{belt}} \succeq 0$ acting strictly on relative belt elongation (guaranteeing zero steady-state viscous drag during constant-velocity circular ballbar moves).
* **Frame stiffness & per-axis structural damping:** Reads `modal_result.structural_damping_{x,y}_ratio` directly (structure-only, excluding `feet_dd`), unifies the 1-DOF frame spring stiffness with `modal.py`'s FE quasi-static structural stiffness, and weights oscillatory modes by the finite-wall ringing energy integral — eliminating the previous 2×–6× damping and bed-center frequency divergence between `mechatronics.py` and `modal.py` (`tests/test_mechatronics_damping_parity.py`).

---

## 4. Time-domain metrology (`gcode/ballbar.py`)

* **ZOH discretization (Van Loan):** $\exp\!\left(\begin{bmatrix}A & B & B_d\\ 0 & 0 & 0\\ 0 & 0 & 0\end{bmatrix}dt\right) = \begin{bmatrix}A_d & B_d & B_{d,d}\\ 0 & I & 0\\ 0 & 0 & I\end{bmatrix}$. This is exact for piecewise-constant inputs, here with $dt = 0.5$ ms. ✓
* **Deviation-coordinate simulation** (`_run_zoh_lti`): starting from $x = 0$ and adding back $u_0$ is valid because the DC gain is $I$ (verified). ✓
* **90° corner:** the Klipper junction speed for a 90° turn is
  $$v_j^2 = a\,\delta\,\frac{\sin(\theta/2)}{1 - \sin(\theta/2)},\qquad \delta = \frac{\text{SCV}^2(\sqrt2 - 1)}{a},\qquad \theta = 90° \;\Rightarrow\; v_j = \text{SCV}.$$
  The code uses $v_j = \text{SCV}$ (`ballbar.py:258`). ✓
* **Trapezoid peak speed:** $v_{peak} = \min\!\left(v_c,\ \sqrt{\tfrac12(v_0^2 + v_1^2) + a\,d}\right)$. ✓
* **ISO 230-4 circularity:** $G_{xy} = \max e_r - \min e_r$, with $e_r = |\mathbf r| - R$. The reversal spikes are generated from three sources:
  1. Stribeck friction, $F = -[F_c + (F_s - F_c)e^{-(v/v_s)^2}]\tanh(v/\varepsilon)$;
  2. a backlash operator of width equal to the ISO 5753 bearing radial clearance;
  3. LPV $\Delta K(\theta)$ applied as a disturbance force.
* **Firmware shaper design damping (`ballbar.py:_resolve_shaper`, 2026-12-05):** Standard Klipper shapers (`ZV`, `MZV`, `EI`, `2HUMP_EI`, `3HUMP_EI`, `ZVDD`) now synthesize their impulse trains using firmware design damping (`shaper_graph.shaper_damping_ratio` / `DEFAULT_SHAPER_DAMPING_RATIO = 0.10`) rather than the plant's coupled damping ratio, matching firmware execution; inverse-model smoothers (`SMOOTH_FLATNESS*`) retain `coupled_damping_{x,y}`.

---

## 5. Lookahead planner & parser (`gcode/simulator.py`, `gcode/parser.py`)

Independent Cartesian belt capacity is checked against the acceleration component on each installed drive. Ballbar reversal play likewise comes from that axis's installed tooth mesh and idler. A linear mover contributes zero belt play. In a sampled XY trace, a pure Z move follows its own trapezoid while XY holds position. An E-only move holds XY for the commanded extrusion distance divided by feedrate. Manifest replay and sweeps pass their minimum cruise ratio into virtual print timing. [Numerical checks](../CODE_AND_MATH_REVIEW_2026-12-05.md#repair-verification)

* **Planner:** backward pass $v_{in,i} \le \sqrt{v_{out,i}^2 + 2a_iL_i}$ followed by a forward pass, both correct. ✓ Segment timing is trapezoidal. ✓
* **Junction speed:** the formula at `simulator.py:188-192` is **not** Klipper's (finding C1).
* **Parser:** handles G0/G1/G90/G91/M82/M83/G92/M204 correctly, converts F from mm/min to mm/s, and detects layers by a +0.02 mm Z increase on extrusion moves.

---

### Print preview modes

[Configured, Recommended and Stress test](../PRINT_DEFECTS.md) feed the same lookahead planner. Configured preserves the machine limits and the file's commands. Recommended also applies achievable acceleration and motor speed limits. For a depositing move of length `L`, filament advance `E` after extrusion overrides and stock area `A`, the commanded volume per distance is `q = E A / L`. Recommended limits speed to `0.98 Q_capacity / q` where capacity is positive. Physical checks still use the installed drives and hotend.

Stress test sets `q = Q_target / v_target` on each extrusion move, so its commanded filament advance is `L q / A` and peak demand is `q v_peak`. For a rest-to-rest trapezoid, `v_peak = min(v_target, sqrt(a L))`. For finite jerk, peak tangential acceleration on a ramp equals jerk times the duration of its rising acceleration phase. [Tests](../../tests/test_print_preview.py) also cover projected Z caps, per-move source lines and full-job inspection counts.

## 6. Verification run (key outputs)

```
FK(IK(p)) max error: corexy 5.7e-14 mm | cartesian 0 | delta 1.7e-13 mm (300 random pts each)
k_theta: 1.8° p=50 → 25.0 N·m/rad ; 0.9° p=100 → 50.0 N·m/rad (static, exactly 2×)
         at 600 rpm: 17.3 vs 24.6 N·m/rad (eta_V 0.69 vs 0.49 — doubled ω_e roll-off)
half-current T_eff/T_hold = 0.625 (linear expectation 0.500)
CoreXY 45° unit force → F_A = 0.707, F_B = 0 (code assumes 0.5)
LPV max Re(λ) [1/s]: voron −7.3, vzbot AWD −11.2, cartesian −5.1, delta −8.6 (open loop);
                     FOC+80 Hz notch −13…−36  → all asymptotically stable; DC gain = I everywhere
Junction speed (SCV = 5): turn 30° code 8.46 / Klipper 17.13 ; 90° 3.22 / 5.00 ;
                          120° 1.97 / 3.22 ; 179.9° 1.12 / 0.10 mm/s
`import printsim.kinematics` alone → ImportError (circular import with printsim.fea.mechatronics)
```

---

## 7. Audit findings table

| ID | Severity | Location | Finding | Concrete fix |
|---|---|---|---|---|
| **C1** | **CRITICAL BUG** | `gcode/simulator.py:183-192` | The junction-speed formula $v = \text{SCV}\sqrt{(1 - \sin\frac\phi2)/\sin\frac\phi2}$ is not Klipper's. It uses the turn angle with sin instead of cos, drops the $(\sqrt2 - 1)$ factor, and a 0.05 floor makes reversal speed nonzero (0.22·SCV). Effects: 90° corners run at 0.64·SCV (contradicting `ballbar.py:258`, which uses SCV); shallow turns are 2× too slow; 180° reversals carry a non-physical velocity jump. This biases `total_time_s`, `avg_print_speed` and ringing heuristics. | Port Klipper `toolhead.py`: `jcos = -dot(d_prev, d)`, `sin_half = sqrt(0.5*(1-jcos))`, `R = sin_half/(1-sin_half)`, `v2 = min(v2_prev, v2, a*δ*R)` with `δ = scv²(√2-1)/a`. Also add the centripetal `0.5*L*tan_half*a` limits. Add a unit test: 90° → SCV, 180° → 0. |
| **M1** | MODERATE ISSUE | `kinematics/solvers.py:347-354` | The CoreXY torque requirement uses the axis-aligned share 0.5, but the worst case for a vector accel limit is the 45° diagonal ($F_A = F/\sqrt2$). Together with the $\sqrt2$ speed already applied at `:332`, the motor margin is overstated by 41% on the force term. The inertia term `alpha_max = a/r_p` (`:345`) should also be $\sqrt2\,a/r_p$. | Use `share = 1/√2` for 2WD and `1/(2√2)` for AWD in the peak case, or evaluate both axis and diagonal cases and take the max. Use `alpha_max = √2·a/r_p` for CoreXY. |
| **M2** | MODERATE ISSUE | `kinematics/solvers.py:223-228` | The AWD cord model uses 4 spans of 0.25(w+d), i.e. a total of 1.0(w+d) versus 2.2(w+d) for 2WD. That gives ~3.6× the 2WD cord stiffness. AWD keeps the same two closed loops; each belt only gains a second motor terminating the long branch. The model inflates AWD drive stiffness, resonance and VFA predictions. It is also inconsistent with the position-dependent AWD model in `mechatronics.py:197-200`. | Derive the spans from the same geometry as `_corexy_branch_details` (carriage→front motor and carriage→rear motor, evaluated at the centre), or simply call `corexy_belt_span_stiffness_matrix(asm, 0.5, 0.5)` so both modules share one model. |
| **M3** | MODERATE ISSUE | `kinematics/solvers.py:10-14` ↔ `fea/mechatronics.py:27-30` | Circular import: `import printsim.kinematics` (or `from printsim.kinematics.solvers import …`) as the first import raises `ImportError`. It only works when `printsim.fea` is imported first. | Move `compute_bracket_stiffness_n_per_m` and `compute_drive_stiffness_details_n_per_m` into `fea/components.py` (or a new `drives.py`), or make the imports in `mechatronics.py` lazy. Add `tests/test_imports.py` that imports each subpackage in a fresh interpreter. |
| **M4** | MODERATE ISSUE | `fea/components.py:501-512`; `schema/printer.py:137-197` (`k_restraint_thermal`) | `k_restraint_thermal` has no unit suffix (values 0/8/12/18/8000), which violates the AGENTS.md unit rule. It is mixed directly with `k_plate_taco` in N/m (~1.2e6 N/m for 6 mm Al at 300 mm). The `arch_fraction` term ≈ 1e-5…7e-3, so the taco amplitude is suppressed 10–250× except for `rigid_4pt`. There is also no Euler buckling threshold check ($P = k_{ax}\Delta \ge P_{cr} = \pi^2 D b/L^2$). | Rename to `k_restraint_thermal_n_per_m` with datasheet-scaled values. Replace the √(fraction) heuristic with a compatibility solve: restraint force $P = k_r(\Delta L_{th} - \Delta L_{plate})$; if $P > P_{cr}$, then $w = (2/\pi)\sqrt{L\,\Delta_{excess}}$. |
| **M5** | MODERATE ISSUE | `gcode/ballbar.py:380-392, 465-467` | An extra first-order "tracking" low-pass is applied to the command: $\tau = L/R + 11$ ms for open-loop, $\omega_p$ for servo. The state-space already contains the stepper load-angle spring $k_{em}$ and the servo loop ($k = m\omega_v\omega_p$), so position lag is double-counted. Klipper's step timing is deterministic, so no 11 ms interpolator lag exists. This produces about −22 µm of artificial radius shrink at 120 mm/s, R = 50 mm ($-v^2\tau^2/2R$). | Remove the filter for `open_loop_stepper` and `foc_servo`, and let the state-space produce the lag. If a current-loop lag is wanted, model it as an electrical state ($L\,di/dt = V - Ri - k_e\omega$) inside $A$. |
| **M6** | MODERATE ISSUE | `gcode/ballbar.py:418-425, 446-477` | ISO 5753 idler-bearing radial clearance is applied as reversal backlash in Cartesian X/Y. In a preloaded belt drive the hub load $2T_0\sin(\theta/2) > 0$ never reverses, so the clearance stays closed and causes no lost motion. For CoreXY, any drive backlash would also act in motor (A/B) space, producing spikes at 45°/135°, not at 0°/90°. The result is spurious quadrant glitches. | Drop the bearing-play backlash, or gate it on $T_0 - F/2 \le 0$, and apply it in motor coordinates through $T$. Put reversal spikes on Stribeck friction (already modelled) plus belt-tooth flank clearance if desired. |
| **M7** | MODERATE ISSUE | `gcode/ballbar.py:301-313` | The ringing comparison windows are asymmetric. The unshaped window starts at `t_corner`, while the shaped window starts at `t_corner + t_shaper_tail`, so the first post-corner transient of the shaped run is never measured. This inflates `ringing_reduction_pct`. | Use the same window for both runs, offset by each run's group delay ($t_{corner} + \bar t_{shaper}$ for shaped, $t_{corner}$ for unshaped), or measure both from `t_corner + t_shaper_tail`. |
| **M8** | RESOLVED | `fea/mechatronics.py` (`close_foc_servo_loop`) | The FOC servo was a fixed PD impedance to ground, and the notch was cascaded on the reference input, a feed-forward prefilter that could not change closed-loop poles or resonance damping. **Fixed 2026-11-30 (audit B-29):** the P-position / P-velocity cascade is closed around each rotor through the current loop (a lag state) and the `BIQUAD_T` notch on the torque command; checked against exact characteristic polynomials and Kalico's simulator (`tests/test_foc_servo_loop.py`). The velocity default moved from 120 Hz to the driver's 450 Hz, which had over-damped the belt mode (ζ 0.40 → 0.11 on the Monolith AWD). Still no integrator (Kalico's simulator has none; static servo stiffness is finite) and no voltage saturation. | Add a velocity-loop integrator and the 48 V bus limit if a measured FOC machine needs them. |
| m1 | MINOR / LIMITATION | `schema/printer.py:618-623` | The `tanh` current saturation overestimates torque below rated current (0.625 vs 0.5 at half current). | Use a linear law below $I_{rated}$ and soft saturation only above it: $T = T_h\,r$ for $r \le 1$, else $T_h[1 + \tanh(\cdot)]$. |
| m2 | MINOR / LIMITATION | `schema/printer.py:631, 625-639` | $k_e = T_h/I_{rated}$ ignores the two-phase holding convention ($T_h \approx \sqrt2\,k_t I$). $\eta_V$ adds back-EMF and $L\omega$ drops as separate magnitudes rather than as a phasor. | Use $k_t = T_h/(\sqrt2 I)$ and $\eta_V = \min(1,\ V/|(R + jN_r\omega L)I + k_e\omega|)$. |
| m3 | MINOR / LIMITATION | `kinematics/solvers.py:187` | ~~The 0.72 holding-to-pull-out factor is uncited.~~ Cited 2026-11-29: it matches full-step pull-out on the LDO 2804AH, Kraken, MOONS' and StepperOnline datasheets (0.66–0.85 $T_h$; theory $\cos 45^\circ = 0.707$), see §1.3. Stiffness $k_\theta$ also ignores load-angle softening $\cos(N_r\theta_L)$. | Add $k_\theta\cos(\arcsin(T_{load}/T_h))$. |
| m4 | MINOR / LIMITATION | `kinematics/solvers.py:397` | Frame belt preload is doubled for AWD, but AWD keeps the same 2 belts. | Use `frame_preload = 2*T0` for both modes. |
| m5 | MINOR / LIMITATION | `kinematics/solvers.py:399-407` | Delta reachability only checks the 4 rectangle corners against arm reach. It ignores the circular bed, carriage-height limits and arm-angle limits. | Sample the circular print disk, and check $z_i \le z_{max}$ and arm angle ≥ ~20°. |
| m6 | MINOR / LIMITATION | `fea/components.py:300-308` | The slip criterion is Euler–Eytelwein × an empirical $(1 + 0.45z_e)$ multiplier. Toothed belts actually fail by tooth jump (ratcheting), not friction slip. | Use the Gates ratcheting-torque tables or a tooth-climb model: $T_s \ge$ the tooth-jump tension for the given $z_e$ and width. |
| m7 | RESOLVED | `fea/components.py` | Tooth shear stiffness replaced by 3D Tet10 pitch-cell FEA (`fea/belt_micromechanics.py`) and Hertz $F_2 = 0.68$ replaced by exact Hertzian elliptic-integral $F_2(0.525) = 0.890607$ matching HIWIN MG Table 3.77 & HG Table 3.5. | Resolved (2026-11-27 / 2026-11-28). |
| m8 | MINOR / LIMITATION | `fea/components.py:72-78, 225-227` | The "Iwan" damping is a constant lookup table; no Iwan/Masing hysteresis element exists. | Rename to `joint_damping_delta`, or implement a parallel-Jenkins Iwan element with amplitude-dependent $\zeta$. |
| m9 | MINOR / LIMITATION | `fea/components.py:478-490` | The bed gradient bow uses the longest side, not the diagonal. For a free square plate, the corner-to-centre bow is ~2× larger. | Use $L_d = \sqrt{L_x^2 + L_y^2}$ for the corner bow, or report both. |
| m10 | MINOR / LIMITATION | `fea/mechatronics.py:431-455` | The Acarnley damping coefficients are fitted. The 0.5% LTI floor (`452-453`) means mid-band instability is flagged but never simulated. | Document the fit source, and expose `zeta_raw` in `to_dict`. Optionally add a linear time-varying (LTV) simulation without the floor. |
| m11 | MINOR / LIMITATION | `fea/mechatronics.py:796-801` | The workspace structural frequency is modulated by uncited empirical factors (0.22/0.14/0.08); FEA is not re-run per grid point. | Re-solve the modal FEA at grid positions (toolhead node moved), or fit the factors from FEA sweeps. |
| m12 | MINOR / LIMITATION | `fea/mechatronics.py:576-582` | The frame mode is calibrated with $k = (m_f + m_c)\omega_s^2$ from the FEA shaper frequency. If the FEA toolhead mode already includes drive compliance, the belt is counted twice. | Calibrate $K_f$ from the FEA with belts constrained rigid, or subtract the belt compliance. |
| m13 | MINOR / LIMITATION | `fea/mechatronics.py:668-670` | The output is the absolute carriage DOF. The print error is nozzle relative to bed, and the bed sits on the frame. | Output $q_c - \beta q_f$, with $\beta$ = bed participation in the frame mode. |
| m14 | MINOR / LIMITATION | `gcode/ballbar.py:497-518` | Stribeck friction is explicit with $\tanh(v/1.5\,\text{mm/s})$. The stability ratio $c_{eff}\,dt/m$ = 0.91 for the Voron preset, but it exceeds 2 for light carriages ($m \to 0.05$ kg) or HGH rails, which causes chatter and spurious spikes. | Use semi-implicit friction (clamp the velocity sign change within a step), or substep the friction at dt/10. |
| m15 | MINOR / LIMITATION | `gcode/ballbar.py:408-414` | Y-axis friction reuses the X-rail carriage data (single carriage). | Use the Y rail profile × number of Y carriages. |
| m16 | MINOR / LIMITATION | `gcode/ballbar.py:500-513` | The LPV $\Delta K$ force is applied only to the carriage, with no reaction on the motor/frame DOFs, so momentum is not conserved. | Apply $-E^T\Delta k\,E\,q$ to the full DOF vector, i.e. rebuild $A_d$ per sector (72 cached expm calls). |
| m17 | MINOR / LIMITATION | `gcode/ballbar.py:541-542` | ISO 230-4 $G_{xy}$ is taken about the commanded centre with no least-squares centre fit. | Fit an LSQ circle (Kåsa) before taking max − min. |
| m18 | MINOR / LIMITATION | `gcode/ballbar.py:95-105`, `simulator.py:103-114` | When $v_0 > v_{peak} \ge v_1$ on short segments, the accel branch uses $+a$ while $t_{acc} > 0$, so the trajectory is wrong (rare: only infeasible segments). | Handle the case where deceleration starts immediately, or ensure the lookahead guarantees feasibility. |
| m19 | MINOR / LIMITATION | `gcode/simulator.py:230, 301` | Volumetric flow is averaged over the segment, which underestimates cruise-phase flow. Filament density is hard-coded to PLA (1.24). | Use $\dot V = (E/L)\,A_f\,v_{peak}$, and take the density from `get_material(filament)`. |
| m20 | MINOR / LIMITATION | `gcode/parser.py:81` | G2/G3 arcs are ignored without updating `pos`, so the next move starts from a stale position (fake long moves). `G1X10` without spaces and `G01` are not parsed. Klipper `SET_VELOCITY_LIMIT` and G10/G11 are not handled. | Linearize G2/G3 (I/J/R) into chords; tokenize with the regex `([A-Z])([-+]?\d*\.?\d+)`; normalize `G0x`. |
| m21 | MINOR / LIMITATION | `kinematics/collision.py:49-51` | The bedslinger Y clearance `fd - (by + 40)` ignores the bed sweep envelope (≈ 2·by). Delta uses rectangular checks. | Use `fd - (2*by + margin)` for the swept-bed envelope, and a circular check for delta. |
| m22 | MINOR / LIMITATION | `kinematics/solvers.py:203-299` vs `fea/mechatronics.py:173-304` | There are two independent drive-stiffness models (fixed span fractions vs position-dependent loops), so the reported `drive_stiffness_n_per_mm` differs from the LPV centre value. | Make one model canonical (see M2). |
| V1 | VERIFIED | `kinematics/solvers.py:121-181` | CoreXY/Cartesian/Delta FK∘IK exact to machine precision; delta lower-root selection correct. | — |
| V2 | VERIFIED | `schema/printer.py:613-615, 641-643` | $N_r$ = steps/4 (50 for 1.8°, 100 for 0.9°); $k_\theta = N_rT_h\eta_V$; 0.9° gives 2× static stiffness. | — |
| V3 | VERIFIED | `kinematics/solvers.py:270-282, 332` | $\sqrt2$ diagonal motor speed; $k_{em} = k_\theta/r_p^2$; CoreXY axis motor factor 2 (2WD) / 4 (AWD) from $x = (A + B)/2$. | — |
| V4 | VERIFIED | `fea/components.py:230-297` | Ernst sag modulus, Gerbert ladder (continuum-consistent), $48EI/L^3$ / $3EI/L^3$ shaft stiffness, Harris bearing $\delta_r$, Stribeck $Q_{max} = 5F/Z$. | — |
| V5 | VERIFIED | `fea/components.py:116-147` | Hertz $E^*$, $R_e = d\sqrt{5.25}$ (f = 0.525), tangent stiffness $1.5\,Q^{1/3}/c$, moment stiffnesses. | — |
| V6 | VERIFIED | `fea/components.py:196, 424-457` | Newmark γ dimensionless; generalized Timoshenko curvature; 3-layer backer compatibility matrix symmetric and correct. | — |
| V7 | VERIFIED | `fea/components.py:482-490, 509, 514-523`; `materials.py:51-73` | Bed gradient bow $L^2\alpha q/8k$; elastica $w = (2/\pi)\sqrt{L\Delta}$; Z drift; Mahieux E(T). | — |
| V8 | VERIFIED | `fea/mechatronics.py:223, 253, 640-666, 487-503` | $K_{cart}$ CoreXY form; $E^T\,\mathrm{diag}(k)\,E$ assembly; state-space units; DC gain = I; all eigenvalues in the LHP; biquad notch realization and cascade exact. | — |
| V9 | VERIFIED | `gcode/ballbar.py:124-163, 258` | Van Loan ZOH exact; deviation-coordinate run valid; 90° junction = SCV. | — |
| V10 | VERIFIED | `gcode/simulator.py:195-201` | Backward/forward lookahead passes and trapezoidal timing are correct (given junction caps). | — |

---

## 8. Key assumptions

* Small-displacement linear elastic springs; stiffnesses linearized about the pretension operating point.
* Stepper electromagnetic stiffness evaluated at a single mid-band operating speed (0.35·rpm_max). The model is LPV in position but LTI in speed.
* Frame represented by one modal DOF per axis, calibrated from the FEA shaper frequency.
* Belts are massless springs; transverse string modes appear only in `pluck_freq_hz`.
* Thermal fields are steady-state with uniform chamber temperature; the bed has a linear through-thickness gradient and is otherwise free.

## 9. References

* Acarnley, P. (2002), *Stepping Motors: A Guide to Theory and Practice*, 4th ed., IET.
* Leenhouts, A. (1991), *The Art and Practice of Step Motor Control*.
* Ernst, H.-J. (1965), *Der E-Modul von Seilen*, Der Bauingenieur 40.
* Gerbert, G. (1972), *Force and slip behaviour in V-belt / toothed-belt drives*; Childs (2014), *Mechanical Design Engineering Handbook*.
* Harris, T. & Kotzalas, M. (2006), *Rolling Bearing Analysis*, 5th ed.
* Newmark, Siess & Viest (1951), *Proc. SESA* 9(1); EN 1995-1-1 Annex B (γ-method).
* Timoshenko, S. (1925), *J. Opt. Soc. Am.* 11(3).
* Mahieux, C. & Reifsnider, K. (2001), *Polymer* 42.
* Klipper `klippy/toolhead.py` (junction deviation), `klippy/extras/shaper_defs.py`.
* ISO 230-4:2005, *Circular tests for NC machine tools*; ISO 5753-1 (radial internal clearance).

### Motor-specific holding torque versus current

For a motor with two or more torque measurements under the same excitation, `StepperSpec.torque_saturation_current_a` enables $T(I)=T_r\tanh(I/I_s)/\tanh(I_r/I_s)$. Kinematics uses the resulting holding torque for the magnetic spring and evaluates the same curve at voltage-limited current. The inverse current calculation uses the corresponding inverse hyperbolic tangent for motor heat. The default current law applies when the field is empty. The separate winding EMF estimate continues to use the rated motor data. [Current-series check and scope](../BELT_AND_MOTOR_STIFFNESS_REVIEW_2026-12-04.md)

### Warm winding resistance, corner belt unloading, TMC4671 import & FOC Bode margins (2026-12-05)

* **TMC4671 peak-to-RMS import parity (`schema/klipper_import.py`, `schema/printer.py`):** Standard Klipper TMC stepper sections (`[tmc2209]`, `[tmc5160]`, etc.) specify `run_current` in RMS amperes per phase, whereas Klipper/Kalico `[tmc4671]` FOC sections specify **peak** phase amperes ($I_{\text{peak}} = \sqrt{2} I_{\text{rms}}$). `import_klipper_config` now detects `[tmc4671]`, divides `run_current` by $\sqrt{2}$ into RMS `StepperSpec.run_current_a` (with explicit provenance note), and sets `kinematics.drive_type = "foc_servo"` when present on XY steppers.
* **Warm winding resistance $R(T_w)$ in voltage limits (`schema/printer.py`, `kinematics/solvers.py`, `kinematics/motor_heat.py`):** `StepperSpec.resistance_at_temp_ohm(winding_temp_c)` applies the IEC 60085 25 °C copper TCR ($\alpha_{\text{Cu}} = 0.003854\text{ K}^{-1}$) identically to `estimated_winding_temp_c`. Optional `winding_temp_c` threads through `pullout_torque_efficiency`, `dynamic_voltage_efficiency`, `torsional_stiffness_nm_per_rad`, `StepperVoltageLimit.from_stepper`, and `stepper_available_torque_nm` (defaulting to `None` = 25 °C for standalone datasheet comparisons). `analyze_kinematics`, `_cartesian_axis_drive`, `build_path_drive_model`, and `estimate_rotary_winding` pass the steady-state operating winding temperature at `frame.chamber_temp_c`.
* **Worst-corner asymmetric belt unloading & two-tier tooth-jump gate (`kinematics/solvers.py`, `gcode/simulator.py`, `engine/evaluator.py`):** Rather than evaluating asymmetric stiffness share `slack_load_share = max(k_1, k_2)/(k_1 + k_2)` only at bed center, `analyze_kinematics` and `_cartesian_axis_drive` sweep workspace extremes via O(1) pure-geometry `_worst_corner_slack_load_share` (zero extra FEA solves; using 2-span loop conservation $s_{2\text{WD}} = k_{\text{short}}/(k_1 + k_2)$ for 2WD and 3-span closed-loop conservation with return span $L_{\text{ret}} \approx L_1 + L_2$, $s_{\text{AWD}} = \frac{1}{2}(0.5 + s_{2\text{WD}})$, for equal-load-sharing 4WD AWD) and enforce two explicit failure tiers: **span unloading** ($T_{\text{slack}} = T_0 - s_{\text{worst}}|F_{\text{loop}}| \le 0$) and **tooth-jump / ratcheting risk** ($T_{\text{slack}} < \max(T_{\text{min,idler}}, 0.20\,|F_{\text{loop}}|)$ or teeth in mesh $Z_{\text{mesh}} = Z_{\text{pulley}}\theta_w / 360^\circ < 6$). `PathDriveModel.evaluate_point` evaluates position-aware CoreXY loop shares via exact bilinear corner-branch interpolation to flag local unloading and tooth-jump along G-code segments.
* **MIMO FOC open-loop stability margins, optional SIMC `PID_VELOCITY_I` & feedforward lag budget (`fea/mechatronics.py`, `kinematics/solvers.py`, `schema/printer.py`, `engine/evaluator.py`):** `compute_foc_loop_stability_margins` breaks the closed cascade of `close_foc_servo_loop` at the motor force inputs and tracks the characteristic loci $\lambda_k(j\omega)$ of $L(j\omega) = H_c(j\omega)\,(1 + \omega_i/(j\omega))\,(K_s G_q(j\omega) + B_s G_v(j\omega))$ to report minimum phase margin (`foc_phase_margin_deg`, gate `< 35°`), upper/lower gain margin (`foc_gain_margin_db`, gate `< 8 dB`), inverse-sensitivity vector margin (`foc_vector_margin`), and gain crossover frequency across both symmetric and AWD differential modes. Opt-in `KinematicsSpec.servo_vel_integrator: bool = False` (and `DriveControlConfig.servo_vel_integrator` / `servo_vel_i_alpha`) adds TMC4671's SIMC velocity-loop integrator $\omega_i = (1-\alpha)\omega_v / 4$ (`x_I' = \omega_i(k_i(r - q) - b_i \dot{q})`), capturing Type-3 conditional-stability lower gain margin and corner anti-resonance PM erosion while defaulting to `False` to match Kalico's FIL simulator and AWD Follower `position_equalizer` sync. `KinematicsReport` also exposes analytical FOC tracking lag without velocity FF ($v_{\max}/\omega_p$) and with velocity FF only ($a_{\max}/(\omega_v\omega_p)$).
* **Bench campaign identification helpers & CLI/Studio drive-safety surfacing (`fea/belt_identification.py`, `engine/diagnostics.py`, `cli.py`, `web/src/components/MetricsPanel.tsx`, `web/src/components/DesignGantrySection.tsx`):** Added WASM-safe pure-NumPy Test 2 (`identify_belt_from_two_length_rig`, `identify_belt_rig_from_csv` → CLI `printsim belt-rig-fit`) to separate pure $EA_{\text{dyn}}$, loss factor $\tan\delta$, and clamp compliance $C_{\text{clamp}}$ via complex compliance regression $C^*(L) = C_{\text{clamp}}^* + L / EA_{\text{dyn}}^*$, plus Test 3 (`identify_modal_stiffness_from_mass_delta`, `parse_raw_adxl_csv`, `compute_high_res_welch_peak`, `identify_modal_stiffness_from_adxl_csvs` with 4.0 s / 0.25 Hz offline Welch window → CLI `printsim mass-delta-stiffness` supporting both scalar Hz and `--base-csv`/`--added-csv` raw Klipper ADXL CSVs) for assumption-free $k_{\text{eff}}, m_{\text{eff}}$ inversion. Surfaced worst-corner slack tension, unloading/tooth-jump status, FOC Bode margins, and FOC feedforward lags across `printsim evaluate`, `printsim diagnose` (`drive_safety` JSON + single-line markdown summary), and the Studio `MetricsPanel`, plus an Engineer-mode `SIMC Velocity Integrator (PID_VELOCITY_I)` toggle in `DesignGantrySection`.
* **Cross-path motor stiffness, NdFeB flux derating, FOC saturation & SIL hydration parity (`schema/printer.py`, `fea/belt_drive_sim.py`, `sil/plant.py`, `sil/belt_sil_bridge.py`, `examples/voron_trident_300.yaml`, `tests/test_stepper_torque_datasheets.py`):**
  - `StepperSpec.torsional_stiffness_nm_per_rad()` now bounds $\eta$ by $\min(\eta_V, \eta_{\text{pullout}})$ so electromagnetic stiffness stays identical below pull-out collapse and drops cleanly to zero past back-EMF voltage collapse.
  - Added `StepperSpec.magnet_flux_retention(magnet_temp_c)` ($\alpha_{B_r} = -0.0012\text{ K}^{-1}$ referenced to 25 °C) with optional `magnet_temp_c` support in `torque_at_rms_current_nm`, `dynamic_voltage_efficiency`, `pullout_torque_efficiency`, `torsional_stiffness_nm_per_rad`, and `StepperVoltageLimit.from_stepper`.
  - `BeltDriveModel.drive_restoring_torque_nm()` now clips `foc_servo` / `closed_loop_stepper` restoring torque at motor peak current and quadrature bus-voltage limits (`voltage_limited_servo`) while staying exact linear inside the envelope.
  - `PlantParams.from_printer_spec()` now hydrates `spec.kinematics.xy_stepper` (`R`, `L`, `J`, `V_bus`, `I_peak`, `K_t`) directly instead of falling through to legacy hardcoded defaults; `PlantParams` and `BeltSilConfig` share `SIL_FOC_DEFAULT_VEL_BW_HZ = 180.0` (rotor-only 4:1 cascade) with optional decoupled `foc_pos_bw_hz`.
  - Aligned `examples/voron_trident_300.yaml` and `StepperSpec` defaults for `ldo_2504ac` to PrintDB / LDO Rev A (`84.5 g·cm²`, `350 g`), and expanded `tests/test_stepper_torque_datasheets.py` with PrintDB's digitized `17HS19-2004S1`, `17HM19-2004S` (0.9°), and `MOONS' MS17HD6P4200` (12/24/36 V) curves.

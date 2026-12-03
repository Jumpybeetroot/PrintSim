# PrintSim Math & Physics Audit — 2026-11-24

Read-only audit of every physics-bearing module. No source file was changed by the audit.
This document is written so that another agent can pick up any finding and fix it without
re-deriving the problem.

## 0. How to use this document

- **Baseline.** Audit ran against the working tree on top of commit `45e7e40`, which had
  uncommitted edits in `engine/evaluator.py`, `fea/bed_plate_fem.py`, `fea/klipper_shaper.py`,
  `fea/mechatronics.py`, `fea/modal.py`, `gcode/ballbar.py`, `geometry/bom.py`,
  `geometry/builder.py`, `kinematics/solvers.py`, `schema/printer.py` and others.
  **Line numbers refer to that working tree and will drift.** Each finding quotes the offending
  expression; grep for the expression, do not trust the line number.
- **Finding IDs** (`A-01`, `B-03`, …) are stable handles. Refer to them in commits and PRs.
- **Groups.**
  - **A** — local bugs. The fix is confined to a few lines and does not need recalibration.
  - **B** — model errors. The formula or model is wrong or inconsistent, but other constants
    have probably been tuned around it. Fixing one of these **changes headline outputs** and
    needs a recalibration pass against `docs/community_touchstones.md`,
    `tests/test_calibration_touchstones.py` and `tests/test_community_realism.py`.
  - **C** — scoring and optimizer design. The physics underneath is fine; the metric measures
    the wrong thing.
  - **D** — catalog values to check against datasheets.
  - **E** — minor inconsistencies and naming.
- **Project rules still apply** (`AGENTS.md`): strict SI inside solvers, suffixed units at the
  boundary, and every physics change needs a test in `tests/` against a closed-form result or a
  monotonic sanity check. Run `uv run pytest -v` and
  `uv run printsim evaluate examples/corexy_voron_style.yaml` before declaring anything done.
- **Tests that pin current behaviour** are listed in section 10. Several findings are deliberate
  calibration choices guarded by a test; changing them means changing the test on purpose.

### Evidence legend

| Tag | Meaning |
|---|---|
| **REPRODUCED** | The lead reviewer re-ran it independently and got the stated numbers. |
| **CODE-CONFIRMED** | The lead reviewer read the quoted code and it is as described; the numbers come from the domain reviewer's own run. |
| **REVIEWER-RUN** | Confirmed numerically by the domain reviewer only; not independently re-checked. |
| **REASONED** | Derived on paper; no numeric confirmation. Treat as a hypothesis until tested. |
| **FROM-MEMORY** | Reference value recalled, not looked up in a datasheet or source. Verify before acting. |
| **DATASHEET-VERIFIED** | Confirmed against manufacturer datasheet, published DSC/laminate references, or upstream Klipper source (added in the 2026-11-24 review addendum). |

The initial audit did not run pytest or external lookups; the 2026-11-24 review and remediation
passes ran the full pytest suite (487 passed), verified all code citations against the live working
tree, resolved the `FROM-MEMORY` datasheet/Klipper claims (`D-01`–`D-06`, `A-20`, `B-07`, `B-12`,
`B-17`), added missed local bugs (`A-23`–`A-26`), expanded section 10, and implemented fixes +
regression tests across **Group A** (`A-01`–`A-23`, `A-25`, `A-26`; `A-24` verified and documented),
**Group C** (`C-01`–`C-09`), **Group B** (`B-01`–`B-20`, plus Rayleigh reflected stepper rotor
inertia on `k_motor` and recalibration against community touchstones), **Group D** (`D-01`–`D-06`,
with `D-01` decomposed into exact datasheet `ea_static_n` × explicit `dynamic_stiffening_factor`
plus exact pulley-to-pulley free-span lengths `(u_rel, v_rel)`), **Group E** cleanups, and
synchronized the 3D Web Studio UI (`web/`, including explicit static + accel dynamic belt tension
breakdowns). Left intentionally deferred: `B-21` (outer-dimension frame node convention), `B-22`
(bedslinger/delta/X-belt mass conventions pinned by existing specs/tests), and unverified `D-07`–`D-09`.

---

## 1. Headline

The core mathematics is correct. Verified against closed form (see section 8): the 12-DOF beam
element and consistent mass matrix, the generalized eigen-solve, Klipper shaper definitions and
smoothing/max-accel formulas, FK/IK for all three kinematics, Hagen–Poiseuille and power-law
pressure drop, the thermal resistance network, MITC4 plate bending, Guyan and Craig–Bampton
reduction, LM-FBS receptance coupling, SIMP sensitivities and Fox–Kapoor/adjoint sensitivities.
**No unit slip (mm/m, g/kg, MPa/Pa, N/mm vs N/m, Hz vs rad/s, °C vs K, deg vs rad) was found in
any module.**

The errors are in the layers that turn those solvers into recommendations and scores: load
patterns, the frequency post-processing in `modal.py`, the motor model, voxel meshing of
brackets, and what the composite score and Pareto objectives actually measure.

## 2. Summary table

| ID | Sev | Area | One line | Evidence |
|---|---|---|---|---|
| A-01 | High | static FEA | Y inertial load share omits hotend mass | CODE-CONFIRMED |
| A-02 | High | static/modal | Deltas get the CoreXY gantry load split | REPRODUCED |
| A-03 | High | kinematics | Delta workspace check tests square bed corners | REPRODUCED |
| A-04 | Med | collision | No tower-height check for deltas | REVIEWER-RUN |
| A-05 | Med | thermal | Chamber temperature never reaches the hotend model | REPRODUCED (grep) |
| A-06 | Med | thermal | Arrhenius shift applied to `K`, should be `K·a_T^n` | CODE-CONFIRMED |
| A-07 | Med | modal | Eigen-solve is not deterministic | REPRODUCED |
| A-08 | Med | shaper | Shaper frequency search capped at 1.35× resonance | CODE-CONFIRMED |
| A-09 | Med | G-code | Parser drops `G2`/`G3` and extrude-only moves | CODE-CONFIRMED |
| A-10 | High | Pareto | "Safe accel" is 1.25× motor limit; constraints at wrong accel | CODE-CONFIRMED |
| A-11 | Low | builder | Torsion constant set from `iy_m4` (probable typo) | CODE-CONFIRMED |
| A-12 | Med | BOM | Z rails sized from the Y-rail profile | CODE-CONFIRMED |
| A-13 | Med | mechatronics | FOC gains sized on 2× the per-motor load | CODE-CONFIRMED |
| A-14 | Med | ballbar | FOC tracking lag counted twice | CODE-CONFIRMED |
| A-15 | Low | sensitivity | Nozzle gyration radius disagrees with mass matrix | REVIEWER-RUN |
| A-16 | Low | mechatronics | Delta reflected rotor mass over-reported | REVIEWER-RUN |
| A-17 | Low | ballbar | Corner benchmark snaps last trapezoid sample | REVIEWER-RUN |
| A-18 | Low | optimizer | Collision penalty applied twice | REASONED |
| A-19 | Low | sensitivity | Compliance share uses `abs(u_rel)` (latent) | REASONED |
| A-20 | Med | ADXL | Raw accelerometer path skips Klipper normalisation | DATASHEET-VERIFIED |
| A-21 | Low | beam FEA | Member self-weight has no fixed-end moments | REVIEWER-RUN |
| A-22 | Low | static FEA | Stress envelope includes pseudo-profile members | REVIEWER-RUN |
| A-23 | High | sensitivity | A-01, A-02, A-07 duplicated in `sensitivity.py`; feet bed rotation omitted | CODE-CONFIRMED |
| A-24 | Med | modal | `awd_sync_mode` damping omitted from `need_custom_psd` branch | CODE-CONFIRMED |
| A-25 | Low | bed FEA | 3-point cone/slotted anchor detection breaks on odd `mesh_n` | CODE-CONFIRMED |
| A-26 | Med | ballbar | Delta `x_state` omits `n_mot == 3` motor init (step impulse at start) | CODE-CONFIRMED |
| B-01 | High | modal | Structure + drive combined as frequencies with different masses | CODE-CONFIRMED |
| B-02 | Med | modal | "Structural frequency" is not a resonance | REVIEWER-RUN |
| B-03 | High | kinematics | Delta motor torque/speed model strongly optimistic | CODE-CONFIRMED |
| B-04 | Med | kinematics | Stepper back-EMF constant mixes peak and RMS | CODE-CONFIRMED |
| B-05 | Med | kinematics | Motor max velocity is a hard corner-speed cut-off | CODE-CONFIRMED |
| B-06 | Med | kinematics | CoreXY motor-limited accel conservative and mislabelled | CODE-CONFIRMED |
| B-07 | High | thermal | Filament specific heat on mixed bases | DATASHEET-VERIFIED |
| B-08 | High | solid FEA | Bracket wall thickness quantised to whole voxels | REPRODUCED |
| B-09 | Med | solid FEA | Stress read at element centroid / mean | CODE-CONFIRMED |
| B-10 | Med | solid FEA | Hex8 fully integrated, shear-locks in bending | REVIEWER-RUN |
| B-11 | Med | beam FEA | 25 mm gyration radius for every lumped mass incl. bed | CODE-CONFIRMED |
| B-12 | Med | components | Hertz row factor 2× high for 4-row carriages | DATASHEET-VERIFIED |
| B-13 | Low | components | Taco-bow model has a unit-ambiguous knob, no buckling threshold | REVIEWER-RUN |
| B-14 | Low | modal | Feet rocking penalty is not a series-compliance term | REVIEWER-RUN |
| B-15 | Med | ballbar | Stepper radial lag is ~90% a hard-coded 11 ms | CODE-CONFIRMED |
| B-16 | Med | G-code sim | "Ringing severity" is not a ringing model | CODE-CONFIRMED |
| B-17 | Low | shaper | Calibration is close to Klipper, not exact (**selection rules ported per firmware 2026-11-30**) | DATASHEET-VERIFIED |
| B-18 | Low | shaper | Synthetic PSD secondary-mode weighting (**cap recalibrated and unresolved upper mode added 2026-11-30**) | REASONED |
| B-19 | Low | shell | MITC4 membrane locks in in-plane bending | REVIEWER-RUN |
| B-20 | Low | shell | Drilling stabilisation ~6 orders below physical | REVIEWER-RUN |
| B-21 | Low | builder | Frame nodes at outer dimensions, spans one profile too long | REASONED |
| B-22 | Low | builder | Moving-mass bookkeeping (bedslinger, delta) | REASONED |
| B-23 | Med | belts | Pulley-wrap bending transition compliance 3x high, counted at the clamp, one averaged radius (**Fixed 2026-11-29**) | REPRODUCED |
| B-24 | High | shaper / FOC | Kalico / FOC feature model 3.8-5.1x more optimistic than Kalico's own simulator: flatness smoother scored on the toolhead bell, notch carved from the PSD, unbuilt features unbounded (**Fixed 2026-11-30**) | REPRODUCED |
| B-25 | Med | damping / belts | Drive-peak damping did not fall with belt tension (**Partially addressed 2026-12-03**: tension-dependent belt cord/elastomer loss factor added; damping MAPE 29.36% → 28.71%, bias −5.46% → −9.2%, frequency MAPE +0.12 pp; still awaits free-decay strand measurement) | PARTIALLY ADDRESSED |
| B-26 | Med | modal / belts | Y-axis gaps behind usable acceleration: modes at one position, no beam-yaw mode, second-mode amplitude from the wrong reference, A/B mismatch missing from the workspace map, no large-deflection check (**Fixed 2026-11-30**) | REPRODUCED |
| B-27 | Med | modal / belts | Usable acceleration scored on corners only: no fine-detail check, no second-mode share at the nozzle, no heat check of a belt tensioned cold (**Fixed 2026-11-30**) | REPRODUCED |
| B-28 | Med | modal / FOC | Workspace frequency map hopped between modes on FOC AWD: Y up to ±22 %, maps left/right asymmetric (**Fixed 2026-11-30**; the spread it left was the servo model's, B-29) | REPRODUCED |
| B-29 | High | FOC / mechatronics | FOC servo a fixed impedance at a 120 Hz velocity loop over-damped the belt mode (ζ 0.40 against Kalico's 0.13) and tripled the FOC AWD bed spread; notch could not cost damping (M8) (**Fixed 2026-11-30**) | REPRODUCED |
| B-30 | Med | modal / Kalico | `kalico_usable_accel` anchored to the user-selected shaper (shrinking/double-penalizing `smooth_flatness*` + `internal` FF); `inverse_model_freq_spread_for_spec` ignored built `belt_freq_map` (**Fixed 2026-12-01**) | REPRODUCED |
| B-31 | Med | shaper / Kalico | Belt-frequency spread across the bed still ±12.3% after Kalico moved its three defaults to ±5% (710e9bb6); fine-detail tables read only at ±3% and ±12.3% (**Fixed 2026-12-02**) | REPRODUCED |
| C-01 | High | scoring | "Deflection under acceleration" is mostly gravity sag | REPRODUCED |
| C-02 | High | scoring | Composite score rises when the machine is derated | REPRODUCED |
| C-03 | Med | bed | Flatness and sag include rigid tilt and mount settlement | REVIEWER-RUN |
| C-04 | Med | schema | `internal_stiffness_n_per_mm` double-counted and remapped | CODE-CONFIRMED |
| C-05 | Med | BOM | BOM mass, FEA mass and two cost models not reconciled | REVIEWER-RUN |
| C-06 | Low | optimizer | Free upgrades and a weak time bonus | REVIEWER-RUN |
| C-07 | Low | Pareto | Gene encoding does not reproduce the baseline | REVIEWER-RUN |
| C-08 | Low | sensitivity | `est_hz_gain` extrapolates a log-derivative linearly | REASONED |
| C-09 | Low | scoring | Dynamics score, flow reference and mode labels | REVIEWER-RUN |
| D-01…09 | — | catalogs | Belt EA, CF shear modulus, rail masses, etc. | DATASHEET-VERIFIED (D-01–D-06) |

---

## 3. Group A — local bugs

### A-01 — Y inertial load share omits the hotend mass
- **Where:** `src/printsim/fea/solver.py:406`
  `th_share = assembly.spec.toolhead.total_mass_g * 1e-3 / max(assembly.y_moving_mass_kg, 1e-6)`
- **Problem:** `toolhead.total_mass_g` excludes the hotend by definition (schema note near
  `schema/printer.py:2388`). `y_moving_mass_kg` is built from `toolhead_moving_mass_kg`
  (toolhead + hotend). `modal.py:1813` already uses the consistent
  `assembly.toolhead_moving_mass_kg`.
- **Effect:** `accel_deflection_y_um`, the combined envelope and Y-case stresses are under-reported.
  Recomputed with the consistent share: voron_style 22.77 → 24.42 µm (+7%), ratrig +10.5%,
  doomcube +27.5%, hyper_corexy +36.5%, monolith +42.5%, vzbot 1.77 → 2.71 µm (+53%).
- **Fix:** use `assembly.toolhead_moving_mass_kg`.
- **Related improvement:** the `(1 − th_share)` remainder goes entirely to the two Y-carriage
  nodes (`solver.py:410-414`, `modal.py:1815-1823`), so X-beam bow under its own inertia is
  missed. A consistent distributed beam load gives 25.9 µm on voron_style (+15% over as-coded).
  Cleanest form is `M @ a` over the moving DOFs.

### A-02 — Deltas get the CoreXY gantry load split
- **Where:** `src/printsim/fea/solver.py:404-416` and `src/printsim/fea/modal.py:1812-1825`.
- **Problem:** for any non-bedslinger the `(1 − th_share)` part of the Y load is put on "other
  gantry nodes" in Y. For a delta, `gantry_node_ids = [c_0, c_1, c_2, toolhead]`, so the tower
  carriages (which only move in Z) receive a Y inertial force. The X case puts everything at the CoG.
- **Evidence:** REPRODUCED. `examples/delta_racer.yaml` is 3-fold symmetric (static
  `kx = ky = 227.3 N/mm`, `x_moving = y_moving`) yet reports `accel_deflection` X/Y =
  **4.19 / 2.86 µm**. The domain reviewer also saw structural 169.0 / 164.6 Hz, shaper MZV vs ZV,
  recommended accel 28 600 vs 34 900 mm/s², and flsun_v400 6.68 / 5.30 µm.
- **Effect:** Y deflection ~20–32% low and a spurious X/Y anisotropy on deltas.
- **Fix:** for `architecture == "delta"` apply the full load at the CoG in both axes (the X pattern).
- **Test idea:** a symmetric delta must give equal X and Y accel deflection and equal structural
  frequencies within tolerance.

### A-03 — Delta workspace check tests the square bed corners
- **Where:** `src/printsim/kinematics/solvers.py:558-566`
  `for px in (0.0, bx): for py in (0.0, by): inverse_kinematics(spec, (px, py, 0.0))`
- **Problem:** a delta's build area is a circle. The square corners are outside it.
- **Evidence:** REPRODUCED. `uv run printsim evaluate examples/delta_racer.yaml` prints
  "Delta arm workspace geometry limit: arm length (310 mm) cannot reach full…". The corner needs
  331.8 mm horizontal reach against L = 310 (racer) and 383.9 against 350 (flsun). The inscribed
  circle is fully reachable with minimum arm angles of 23.2° and 21.8°.
- **Effect:** both shipped delta examples report `delta_workspace_valid = False`.
- **Fix:** test the circle of radius `min(bx, by) / 2` at `z = 0` and `z = bz`, and enforce a
  minimum arm angle (about 20°). `check_trajectory_bounds` should be cylindrical for delta.

### A-04 — No tower-height check for deltas
- **Where:** `src/printsim/kinematics/collision.py:43-47` (generic
  `overhead_z = 85.0 + 0.5 * ez` and rectangular X/Y clearances for every architecture).
- **Evidence:** REVIEWER-RUN. Carriages must reach 627 mm (racer) and 759 mm (flsun) above the
  bed. With the racer frame cut to 600 mm, `check_frame_clearance` still returns no collision and
  `clear_z = +155 mm`. Stock `clear_z` reads 335 mm where the true figure is about 50 mm.
- **Fix:** for delta, require `max(z_i)` + carriage height + effector height to fit the frame height.

### A-05 — Chamber temperature never reaches the hotend thermal model
- **Where:** `src/printsim/thermal/hotend.py:150` and `:386` (`t_amb = he.ambient_temp_c`).
- **Problem:** `frame.chamber_temp_c` ("Ambient/heated enclosure chamber air temperature",
  `schema/printer.py:1750`) is read by belts, brackets, components and RCSA but by nothing under
  `thermal/`. Every example hard-codes `ambient_temp_c: 25`.
- **Evidence:** REPRODUCED by grep (`grep -rn chamber_temp_c src/printsim` shows no hit in
  `thermal/`). Reviewer run: ABS cold side is 37.50 °C at both chamber 25 and chamber 65; setting
  hotend ambient to 65 by hand gives 75.3 °C (ABS) and 73.2 °C with `heat_creep_risk = True` (PLA).
- **Effect:** heat-creep risk, steady loss, heat-up time and Graetz inlet temperature are wrong
  for any enclosed build; cold side under-predicted by about the chamber rise.
- **Fix:** use `max(he.ambient_temp_c, frame.chamber_temp_c)`, or drop the duplicate field. Check
  how the hotend solver is called so the frame value is actually available there.

### A-06 — Arrhenius shift applied to `K` instead of `K·a_T^n`
- **Where:** `src/printsim/thermal/hotend.py:476-477`
  `k_melt_pa_sn = fil.power_law_k_pa_sn * a_t`
- **Problem:** time–temperature superposition gives `η(γ̇, T) = a_T · η_ref(a_T · γ̇)`. For a power
  law `η = K γ̇^(n−1)` this is `K(T) = K_ref · a_T^n`. The catalog activation energies
  (65–95 kJ/mol) are zero-shear magnitudes, so `a_T` is a true shift factor.
- **Evidence:** formula REASONED; numbers REVIEWER-RUN. PLA at +20 °C: code multiplies `K` by 0.46
  and pressure-limited flow by 8.6×; correct is 0.756 and 2.2×. At −20 °C: flow 0.10× vs 0.43×.
- **Effect:** none at the default temperature (`t_ref` equals print temperature, so `a_T = 1`).
  Pressure limit, push force and ΔP become over-sensitive whenever `target_temp_c` differs.
- **Fix:** `k_melt_pa_sn = fil.power_law_k_pa_sn * a_t ** fil.power_law_n`. The existing `test_t3`
  only checks monotonicity and will still pass.

### A-07 — Eigen-solve is not deterministic
- **Where:** `src/printsim/fea/modal.py:1245-1252`
  `eigsh(k_csc, k=k_scan, M=m_csc, sigma=0.0, which="LM", OPinv=op)` with no `v0`
  (path taken when `n_free > 250`).
- **Evidence:** REPRODUCED. Three consecutive `evaluate_printer` calls on
  `corexy_voron_style.yaml` produced three different hashes of the modal result; `f0` agreed only
  to ~1e-11. The domain reviewer saw the nozzle component of mode 1 flip between +0.4594 and
  −0.4594 (scipy 1.17.1). Scalars are stable to rounding.
- **Effect:** `nodal_vectors` / `nodal_rotations` signs flip run to run (animation phase, snapshot
  tests, caching, API diffs); degenerate pairs can rotate arbitrarily. Violates the determinism
  rule in `.agents/rules/physics-and-fea.md`.
- **Fix:** pass a fixed `v0` (for example `ones / sqrt(n)`) and apply a sign convention (largest
  component, or nozzle component, positive).

### A-08 — Shaper frequency search capped at 1.35× the resonance
- **Where:** `src/printsim/fea/klipper_shaper.py:708-710`
  `lo_f = min(max(12.0, center_f * 0.7), 210.0)`
  `hi_f = min(215.0, max(lo_f + 4.0, center_f * 1.35))`
- **Problem:** Klipper scans every shaper over its whole frequency range. Multi-hump shapers are
  optimal well above the resonance (about 1.55× for 2HUMP_EI, about 1.85× for 3HUMP_EI). The cap
  pins both at the upper bound.
- **Evidence:** numbers REVIEWER-RUN against a from-scratch Klipper `fit_shaper` on the repo's own
  synthetic PSD (80 Hz peak):

  | Shaper | Repo freq (Hz) | Repo max accel | Reference freq (Hz) | Reference max accel | Smoothing repo vs ref |
  |---|---|---|---|---|---|
  | 2HUMP_EI | 107.1 | 12 800 | 123.4 | 16 931 | 0.049 vs 0.039 |
  | 3HUMP_EI | 107.1 | 8 400 | 147.6 | 15 950 | 0.071 vs 0.041 |

  The same pinning at exactly 1.35× appears at 45, 52+66 and 120 Hz.
- **Effect:** max accel for those two shapers under-reported 25–47%, score inflated 1.3–1.9×. Hits
  specs with `input_shaper: 2hump_ei/3hump_ei` directly and biases AUTO against them.
- **Fix:** scan per shaper up to about 2.0× `center_f` for multi-hump shapers, or the full
  `[MIN_FREQ, MAX_FREQ]` range; scale the Stage 1 coarse grid count proportionally (~1–1.5 Hz
  spacing, instead of a fixed 35 points) so wider windows do not miss narrow ZV troughs.

### A-09 — G-code parser drops arcs and extrude-only moves
- **Where:** `src/printsim/gcode/parser.py:81` (`elif cmd in ("G0", "G1"):`) and `:105`
  (`if float(np.linalg.norm(new_pos - pos)) > 1e-5:` discards zero-length XYZ moves).
- **Problem:** (a) an arc is neither tessellated nor used to update position, so the next `G1`
  becomes a straight chord from the arc start, and in `M83` mode the arc's E is lost.
  (b) Retract/unretract moves vanish, so the planner joins travel and print directly. In Klipper a
  non-kinematic move forces the junction speed to zero and the retract time is real.
- **Evidence:** REVIEWER-RUN. An 8-line test with one `G2` gave a chord (20,0)→(30,20) and parsed
  E = 1.3 mm against 1.9 mm true. The print-time effect is REASONED.
- **Fix:** tessellate `G2`/`G3` (I/J/R forms); preserve signed `dE` on E-only moves (don't clamp
  negative retracts to `0.0` in `parser.py:111`), and update `simulator.py:99-100` to compute
  duration `|dE| / F` and force `junction_v = 0` on zero-length E-only entries. Lower priority:
  parse `SET_VELOCITY_LIMIT ACCEL=` and `M204 T`.

### A-10 — Pareto "safe max accel" exceeds the motor limit
- **Where:** `src/printsim/engine/pareto.py:548-551`
  `safe_accel = min(recommended_max_accel_mm_s2, max_safe_accel_motor_mm_s2 * 1.25)`;
  constraints `g1..g3` at `:555-557`.
- **Problem:**
  - `max_safe_accel_motor_mm_s2` is already the torque-balance limit including the safety factor
    (`kinematics/solvers.py:501-513`). Multiplying by 1.25 removes most of that margin.
  - Inconsistent with `evaluator._compute_motion_limits` (min of shaper, motor, belt at 1.0×) and
    with the simulator's step-skip threshold (1.15×).
  - `belt_max_accel_mm_s2` is ignored.
  - Overtension, shaft-bending and deflection are evaluated at the baseline's
    `kinematics.max_accel_mm_s2`, not at the advertised accel.
- **Evidence:** numbers REVIEWER-RUN (pymoo, pop 16, 6 gen, seed 42). "Sweet Spot (Knee)"
  advertises 36 610 mm/s² = 1.25 × motor limit 29 288. Re-evaluated at 36 610: torque margin 1.10,
  `step_skip_risk = True`, 1020 of 1020 extrusion moves flagged, composite 82.0 → 64.1.
  "Fastest Safe Accel" advertises 47 700 against a motor limit of 44 942.
- **Fix:** `safe_accel = min(shaper, motor, belt)` by reusing `_compute_motion_limits`, then
  evaluate kinematic constraints (`belt_overtension_risk`, `shaft_bending_risk`, `step_skip_risk`,
  `belt_slip_risk`) at `safe_accel`. **Caveat (A-10 / C-01 clash):** do *not* use static deflection
  evaluated at each candidate's own `safe_accel` as the 3rd Pareto objective `"Stiffest Nozzle"` —
  a 4× stiffer high-accel build sees 4× higher inertial force and can show larger µm deflection than
  baseline (breaking `test_pareto.py:79`). Use compliance (`µm/g` or `1 / k_min`) or deflection at a
  fixed reference acceleration for `f[2]`, and watch `test_pareto.py:69` (`elapsed_s < 8.0`).

### A-11 — Torsion constant set from `iy_m4` on dual-belt-sync side rails
- **Where:** `src/printsim/geometry/builder.py:3825` and `:3832`
  `"j_m4": m_side.profile.iy_m4 * 2.5` (the adjacent line is `"iz_m4": … iz_m4 * 4.0`).
- **Evidence:** numbers REVIEWER-RUN on `vzbot_330_awd`: J becomes 1.7e-8 m⁴, 15.5× the catalogue
  1.1e-9 instead of 2.5×. `f1` is 111.6 Hz as coded and 101.2 Hz with `j_m4 * 2.5`; recommended
  accel unchanged.
- **Caveat:** may be a deliberate rod-holder clamp stiffening; the comment does not say. Confirm
  intent, then either fix to `m_side.profile.j_m4 * 2.5` or document the choice.

### A-12 — BOM sizes Z rails from the Y-rail profile
- **Where:** `src/printsim/geometry/bom.py:1010`
  `_add_rail_and_carriage("Z", "Z-Axis", y_rail_prof.id, z_rail_qty, z_rail_len, z_rail_qty)`;
  same pattern at `:1029` (bedslinger) and `:1033` (delta).
- **Problem:** the FEA builder uses `spec.bed.z_rail_profile` (`builder.py:4097-4106`).
- **Evidence:** numbers REVIEWER-RUN. Example spec (z_rail mgn12, y_rail mgn9): BOM lists
  4 × 128 g = 512 g of MGN9H; the FEA carries 4 × 325 g = 1.30 kg of MGN12. voron_trident_300:
  BOM 384 g MGN9 against MGN12 in the FEA. delta_racer: BOM 1.209 kg MGN12 towers against 0.749 kg
  MGN9 in the FEA. Masked wherever Y and Z profiles coincide.
- **Fix:** use `spec.bed.z_rail_profile` and skip the line when it is `"none"` (note
  `bom.py:970-1008` already reads `z_rail_profile` for `leadscrew_dual_belt_sync`, and `steel_rod_*`
  profiles should be labelled as smooth rods + linear bearings rather than `"Linear Rail"`).

### A-13 — FOC gain sizing uses twice the true per-motor load
- **Where:** `src/printsim/fea/mechatronics.py:585-600`
  (`m_car_per_mot = 0.5 * (m_cx + m_cy)` for 2WD, `0.25 * (m_cx + m_cy)` for AWD, the X/Y average
  for Cartesian), consumed at `:455-458` (`m_eff = m_ref_1 + m_carriage_per_motor`).
- **Problem:** with `a = x + y`, `b = x − y`, the carriage mass matrix in motor coordinates is
  `(1/4)[[mx+my, mx−my],[mx−my, mx+my]]`. Per-motor load is `m_cx / 2` for an X move and
  `m_cy / 2` for a Y move (diagonal entry `(m_cx + m_cy) / 4`); AWD is half again.
- **Evidence:** numbers REVIEWER-RUN:

  | Machine | `m_eff` used (kg) | True load X move | True load Y move | Achieved velocity-loop BW X / Y (spec 120 Hz) |
  |---|---|---|---|---|
  | Voron 2WD | 0.921 | 0.393 | 0.696 | 281 / 159 Hz |
  | Monolith AWD | 0.471 | 0.242 | 0.396 | 233 / 142 Hz |
  | Bedslinger | 0.999 | 0.585 | 1.413 | 205 / 85 Hz |

- **Effect:** FOC `k_em` and `b_em` are 1.3–2.3× too high relative to the labelled
  `servo_vel_bw_hz` / `servo_pos_bw_hz`; FOC coupled damping and frequency are optimistic. The
  closed-loop stepper `b_em` floor is affected the same way.
- **Fix:** `(m_cx + m_cy) / (2 * n_mot)` for CoreXY (or reflect Cartesian mass into motor space via
  `T_cart⁻ᵀ M T_cart⁻¹`, *not* `Tᵀ M T` since `q_m = T_cart q_c`). Use per-motor `k_em[i]`,
  `b_em[i]` sized from `m_cx` and `m_cy` for Cartesian.

### A-14 — FOC servo tracking lag counted twice in the ballbar
- **Where:** `src/printsim/gcode/ballbar.py:383-396`
  (`omega_track = 2π · servo_pos_bw_hz` → `alpha_trk` pre-filter) together with
  `src/printsim/fea/mechatronics.py:452-458`
  (`b_em = m_eff * omega_v; k_em = m_eff * omega_v * omega_p`).
- **Problem:** the plant already contains the position/velocity cascade lag, because `b_em` acts
  on absolute motor velocity with no velocity feed-forward, so following error
  `= b_em / k_em · v = v / ω_p`. The ballbar then filters the command with a second first-order
  lag of the same time constant.
- **Evidence:** numbers REVIEWER-RUN (voron_style, `foc_servo`, R = 50 mm, 120 mm/s): plant alone
  −3.47 µm; pre-filter alone −5.84 µm; simulated `mean_radial_lag` −13.29 µm (remainder is shaper
  smoothing). voron_monolith_awd: −4.39 / −5.84 / −10.31 µm.
- **Effect:** FOC mean radial lag over-stated roughly 2–3×; FOC-vs-stepper comparisons biased
  against FOC.
- **Fix:** for `foc_servo` skip the pre-filter, or keep it and add velocity feed-forward so the
  plant has no following error.

### A-15 — Nozzle gyration radius in sensitivities disagrees with the mass matrix
- **Where:** `src/printsim/fea/sensitivity.py:970`
  (`rot_i = node.lumped_mass_kg * (0.025**2)` for every node) vs `fea/beam3d.py:248` and
  `fea/modal.py:782` (`r_gyr = 0.007 if node.role == "nozzle" else 0.025`).
- **Evidence:** REVIEWER-RUN via the Fox–Kapoor sum rule (mass sensitivities should sum to
  `−f/2`): ratio 1.0003 on the bedslinger, 1.0001 on deltas, 1.0000 elsewhere.
- **Fix:** share one helper. Do this together with B-11.

### A-16 — Delta `reflected_rotor_mass_g` over-reported
- **Where:** `src/printsim/fea/mechatronics.py:600` (`reflected_per_axis = 1.5 * m_ref_1`).
- **Problem:** omits the arm Jacobian factor. The dynamics use `T_cart` correctly; only the
  reported number is wrong.
- **Evidence:** REVIEWER-RUN: the model's own `Tᵀ T` diagonal is 0.593 (delta_racer) and 0.500
  (flsun_v400) against the reported 1.5.
- **Fix:** report `mean(diag(T_cartᵀ T_cart)) * m_ref_1`.

### A-17 — Corner benchmark snaps the last trapezoid sample
- **Where:** `src/printsim/gcode/ballbar.py:108-120`
  (`t_arr = arange(0, t_tot + 0.5*dt, dt)` then `s_arr[-1] = dist_m`).
- **Evidence:** REVIEWER-RUN: last-step velocity 9.5 mm/s instead of 5 mm/s, a 2.25 µm position
  step at the corner. Small against 96 µm unshaped ringing, not negligible against the 4.6 µm
  shaped residual.
- **Fix:** sample both legs on one continuous time base (evaluate `s(t)` analytically across the
  junction).

### A-18 — Optimizer applies the collision penalty twice
- **Where:** `src/printsim/engine/optimizer.py:75-76` returns `composite − 30` although composite
  already carries the 30-point collision penalty (`evaluator.py:522`) and is clamped at 0; it
  also bypasses the selected objective.
- **Evidence:** REASONED.
- **Fix:** one collision penalty, or a hard constraint.

### A-19 — Compliance share divides by `abs(u_rel)` and clips negatives
- **Where:** `src/printsim/fea/sensitivity.py:742-744`, `:830-832`, `:874-876`
  (`max(0.0, -dux / max(abs(u_rel_x), 1e-12))`).
- **Problem:** the exact decomposition is `share_e = λᵀ K_e u / u_rel`, which sums to 1 with the
  sign of `u_rel`. With `abs()`, a negative `u_rel` flips every share negative and they all clip
  to zero.
- **Evidence:** REASONED for the failure. The reviewer confirmed `u_rel_x` and `u_rel_y` are
  positive on all 10 example specs, so it does not bite today.
- **Fix:** divide by the signed `u_rel`.

### A-20 — Raw accelerometer CSV path skips Klipper's normalisation
- **Where:** `src/printsim/fea/adxl_calibration.py:467-485` (Welch output used as-is) and
  `:443-446` (takes the single `accel_x` / `accel_y` column).
- **Problem:** **DATASHEET-VERIFIED** against upstream Klipper `shaper_calibrate.py`:
  `process_accelerometer_data` sums `psd_x + psd_y + psd_z`, and `normalize_to_frequencies()` does
  `psd /= (freq_bins + 0.1)` plus an exponential taper
  `psd[low] *= exp(-(2*MIN_FREQ / (f + 0.1))² + 1)` below `2 * MIN_FREQ` (`10 Hz`) before fitting.
  Exported `resonances_*.csv` files are already normalised, so the PSD-CSV path is fine; the raw
  path is not equivalent.
- **Evidence:** size of effect REVIEWER-RUN on a synthetic 5–133 Hz sweep with modes at 48 and
  110 Hz: secondary/primary peak ratio 0.62 raw vs 0.27 normalised; recommendation shifts from
  EI @ 39.6 Hz / 2900 mm/s² to EI @ 42.6 Hz / 3400 mm/s².
- **Also:** the column pick accepts `accel_x` whenever its std > 1e-9, which is always true with
  noise, so a rotated sensor is silently analysed on the wrong axis.
- **Fix:** for raw input compute Welch on all available acceleration columns, sum, divide by
  `(f + 0.1)`, and apply Klipper's smooth low-frequency taper below `2 * MIN_FREQ`.
- **Correction (2026-11-30):** "exported `resonances_*.csv` files are already normalised" is wrong.
  TEST_RESONANCES saves its PSD before `normalize_to_frequencies()`. `calibrate_shaper.py`
  normalises unless the header has shapers (`',shapers:' not in header` in current Klipper,
  `'mzv' not in header` before), and fits `psd_xyz`. The PSD-CSV path now does the same
  (`load_shaper_fit_psd`), and so do the whole measured side of the ADXL report and the KB CSV
  extractor (`parse_klipper_shaper_csv`); see
  `docs/physics/02_modal_adjoint_shaper.md` §4.4.

### A-21 — Member self-weight lumped as two nodal forces
- **Where:** `src/printsim/fea/beam3d.py:201-204` (no fixed-end moments).
- **Evidence:** REVIEWER-RUN. Cantilever self-weight tip sag: 1 element 26.2 µm vs exact 19.7
  (+33%), 2 elements +8%, 4 elements +2%, 16 elements +0.1%. A single fixed–fixed element gives
  zero sag.
- **Effect:** small; gravity sag is dominated by lumped masses.
- **Fix:** add consistent moments `±wL²/12` in local axes.

### A-22 — Stress envelope includes pseudo-profile members
- **Where:** `src/printsim/fea/beam3d.py:269-318` / `src/printsim/fea/solver.py:526-551`.
- **Problem:** `toolhead_mount` / `nozzle_stem` use stiffness-calibrated pseudo-profiles, so
  `M·c/I` on them is not a stress, yet they enter `max_von_mises` / `min_safety_factor`. Also
  `tau_torsion = T * r_eff / J` uses the outer half-width with the open-section torsion constant
  (correct for closed tubes, about 5× conservative for T-slot).
- **Evidence:** REVIEWER-RUN: the min-SF member is `toolhead_mount` on the bedslinger (SF 159) and
  both deltas (SF 201 / 169).
- **Effect:** cosmetic at these stress levels (all < 6 MPa), but the "peak stress part" label can
  point at a pseudo-member.
- **Fix:** exclude pseudo-profile members (`toolhead_mount`, `nozzle_stem`, virtual `role == "bed"`
  members, and delta rigid links `car_link_*` / `eff_link_*`) from stress envelopes.

### A-23 — A-01, A-02, and A-07 are duplicated in `sensitivity.py` (plus missing feet bed rotation)
- **Where:** `src/printsim/fea/sensitivity.py:106-113` (`eigsh` without `v0`), `:483-498` and
  `:542-555` (hotend mass omitted from `th_share` AND CoreXY gantry split applied to delta tower
  carriages), `:500-508` (omits bed rotation coupling when `has_feet=True`).
- **Evidence:** CODE-CONFIRMED (found in the 2026-11-24 review pass).
- **Effect:** adjoint compliance shares and modal sensitivity rankings carry the same hotend-mass
  under-count, delta X/Y anisotropy, and eigensolver sign non-determinism as `solver.py`/`modal.py`.
- **Fix:** apply the A-01, A-02, and A-07 fixes in `sensitivity.py` as well, and include bed
  rotation in `c_x`/`c_y` when `has_feet=True`.

### A-24 — `awd_sync_mode` damping omitted from `need_custom_psd` in `modal.py`
- **Where:** `src/printsim/fea/modal.py:302-322` (`zeta_eff` adds `delta_zeta_awd + delta_zeta_active`,
  but `need_custom_psd` checks only `delta_zeta_active > 0.0`, `notch_hz`, and `is_flatness_corexy`).
- **Evidence:** CODE-CONFIRMED (in uncommitted edits on top of `45e7e40`).
- **Effect:** enabling `awd_sync_mode` without `toolhead_imu_active_damping` feeds the higher
  `zeta_eff` into the peak-normalized-to-100 PSD path (widening the peak at fixed height, worsening
  vibrations), then abruptly switches to `(zeta_base / zeta_eff)²` peak attenuation at `:394` once
  active damping is toggled on.
- **Resolution (2026-11-24):** empirically tested adding `delta_zeta_awd > 0.0` to
  `need_custom_psd` (`normalize_flag=False`); doing so activates `tie_w=0.02` in
  `klipper_shaper.py` and causes a spurious ZV→MZV drop (`49 400 → 42 500 mm/s²` on
  `voron_monolith_awd`). Left on the normalized PSD path with an explanatory comment in
  `modal.py:322-326`; revisit only together with `B-17` / `B-18` shaper calibration.
- **Update (2026-11-30, B-24):** the custom-PSD branch (`need_custom_psd`, `normalize_flag=False`,
  `tie_w=0.02`) is no longer reached from `modal.py`. Notch, IMU damping and the flatness smoothers
  all go through the normalized path now, so the abrupt switch described above is gone.

### A-25 — 3-point bed mount anchor detection breaks on odd `mesh_n`
- **Where:** `src/printsim/fea/bed_plate_fem.py:206-222` (`kelvin_cone_vee_flat` and
  `slotted_3pt_bakelite` detect the rear-center anchor via `abs(rx) < 1e-6`).
- **Evidence:** CODE-CONFIRMED (in uncommitted edits on top of `45e7e40`).
- **Effect:** whenever `solve_bed_plate_fem` is called with an odd `mesh_n` (grid nodes do not land
  on `x = 0`), `abs(rx) < 1e-6` is `False` for all three anchors, leaving the cone anchor unpinned.
- **Fix:** identify the 3rd anchor by index (`idx == n_anc - 1`) or proximity to `(0, +0.375)`.

### A-26 — Delta ballbar leaves motor states uninitialized (`n_mot == 3`)
- **Where:** `src/printsim/gcode/ballbar.py:443-457` (`x_state` initialization handles `n_mot == 2`
  and `n_mot == 4` only).
- **Evidence:** CODE-CONFIRMED (found in the 2026-11-24 review pass).
- **Effect:** on Delta printers (`n_mot == 3`), motor positions start at `0.0` while the effector
  starts at `(0, +R)`, injecting a start-of-circle belt step impulse.
- **Fix:** initialize `x_state[2 : 2 + n_mot]` from `T_cart @ [0.0, R]` for `n_mot == 3`.

---

## 4. Group B — model errors (need recalibration)

### B-01 — Structure and drive combined as frequencies with different masses
- **Where:** `src/printsim/fea/modal.py:292`
  `f_eff = 1.0 / math.sqrt(1.0 / structural_hz**2 + 1.0 / drive_hz**2)` and the compliance shares
  at `:251-274` (`(1/f_i²) / Σ(1/f_j²)`).
- **Problem:** `1/f²` is a compliance proxy only if every `f` uses the same mass. `drive_hz` uses
  the moving mass (0.3–0.45 kg in X); `structural_hz` comes from locked-belt frame modes whose
  modal mass is many kg. Correct series form is
  `1/f_eff² = 4π² · m_moving · (c_struct + 1/k_drive)`, or better, put `k_drive` into `K` and
  solve the coupled eigenproblem. Two-DOF illustration: a 10 kg frame mode at 60 Hz carrying
  0.5 kg on a 60 Hz drive spring gives 54.4 / 67.9 Hz exactly; the Dunkerley form gives 42.4 Hz.
- **Evidence:** numbers REVIEWER-RUN. The toolhead was split from the X beam with the repo's own
  `k_drive` and re-solved with the repo's `K`, `M` (X axis):

  | Machine | Coupled dominant nozzle mode (Hz) | Code `f_eff` (Hz) | True frame share | Reported frame share |
  |---|---|---|---|---|
  | bedslinger | 70.0 | 57.6 | — | — |
  | voron_style | 79.6 (plus frame mode 40.7) | 49.7 | 33% | 69% |
  | ratrig | 132.0 | 72.6 | 22% | 67% |
  | monolith | 175.2 / 227.5 | 141.8 | 18% | 54% |
  | vzbot | — | — | 13% | 49% |

  Y agrees within ~5–10% because the moving mass is large there.
- **Effect:** X effective frequency 18–45% low, recommended X accel (∝ f²) 1.5–3× low, and
  `primary_bottleneck = frame` reported where drive compliance dominates.
- **Caveat — read before fixing:** this is a documented approximation, and the current outputs
  (Voron X ≈ 50 Hz) sit near field values. `k_drive` and frame stiffness are probably calibrated
  around it (see D-01: belt EA is about 2.6× the cited Gates figure). **A formula swap alone will
  move every X number away from the touchstones.**
- **Fix:** compute shares from compliances (static `c_struct` from the existing unit-load solve,
  `1/k` for drive parts) and `f_eff` from `m(c_s + c_d)` or a coupled solve; then recalibrate.

### B-02 — "Structural frequency" is not a resonance
- **Where:** `src/printsim/fea/modal.py:1322-1353` (`_geometric_car_freq`) and `:1390-1433`
  (`_dunkerley_overhang_struct`).
- **Problem:** the value is `exp(Σ c_k ln f_k / Σ c_k)` over modes with positive carriage
  compliance, then reduced by `4π²[(m_cog + m_noz)·Δc_cog + m_noz·Δc_noz]`.
  (i) Modes with negative modal compliance are dropped rather than summed (monolith X: −0.052 of
  +0.292 µm/N). (ii) The result depends on how many modes are scanned. (iii) The FE model already
  contains the CoG and nozzle masses on flexible links, so adding overhang compliance again
  double-counts it.
- **Evidence:** REVIEWER-RUN. voron_style X: the racking mode at 40.8 Hz carries 1.36 of
  2.48 µm/N, yet reported structural is 59.8 Hz. Bedslinger X: structural 87.9 Hz is below the
  lowest X mode in the model (91.9 Hz). Mode-count sensitivity: voron_trident X 47.1 Hz (16 modes)
  vs 70.5 Hz (56, default); doomcube X 202.8 (default) vs 217.0 (100 modes), accel 76 600 vs
  81 300.
- **Effect:** `structural_freq_hz` can sit 5–50% from the mode holding most of the compliance;
  ~5–7% truncation drift. An explicit calibrated heuristic — an inconsistency, not a coding slip.
- **Fix:** use nozzle receptance directly (the nozzle node exists), sum signed residues, and feed
  all `(f_k, R_k)` into the PSD synthesis instead of collapsing to one frequency.

### B-03 — Delta motor torque and speed model is strongly optimistic
- **Where:** `src/printsim/kinematics/solvers.py:476-485`
  (`share = 0.65`, `alpha_per_a = 1.0 / r_p`, `f_eff = m_x * a_max_m_s2 + f_fric`) and `:447-448`
  (`motor_lin_v = v_max_m_s * (1.4142 if corexy else 1.0)`).
- **Problem:** carriage motion follows the Jacobian `dz_i/dx = −(x − x_i)/h_i` with
  `h_i = sqrt(L² − d_i²)`. At centre the carriage/effector speed ratio is `R/h` and the peak
  single-carriage force is `(2/3)(h/R)·m·a` — about 1.06·m·a for the shipped geometry, not 0.65.
  Near the perimeter the speed ratio is `d/h`, well above 1. Gravity hold and carriage mass
  (`gantry.carriage_mass_g`) are missing altogether.
- **Evidence:** numbers REVIEWER-RUN (analytic Jacobian matches finite-difference IK to 2.5e-10).
  delta_racer: speed ratio 0.63 at centre, 1.06 at half radius, 2.34 at perimeter; peak motor
  torque at perimeter 0.068 N·m with gravity (0.061 without) against code `t_req` 0.0373; static
  hold alone 0.013–0.023 N·m. flsun_v400: ratio up to 2.50; 0.0685 N·m against code 0.0332.
- **Effect:** required torque under-stated about 1.8–2×, peak motor rpm about 2.3–2.5× (code
  900 rpm, real about 2100 rpm at the perimeter). The reported 6.0× margin and 69 396 mm/s²
  `motor_max_accel` are not credible.
- **Fix:** evaluate
  `τ_i = r·(J⁻ᵀ·m_e·(a + g_vec) + m_c·(J·a + g)) + (J_rot/r)·J·a` over a perimeter/direction sweep
  (note: `_builder_delta.py:61` stores `gantry.carriage_mass_g` as the **total** mass of all 3
  carriages, so per-carriage `m_c = carriage_mass_g / 3.0`; `g_vec = [0, 0, g]`), and use
  `max|J·u|` for `max_rpm` and the velocity limit. Also update the ad-hoc Delta `drive_branches = 2.5`
  factor in `solvers.py:345-349` to use the Jacobian.

### B-04 — Stepper back-EMF constant mixes peak and RMS
- **Where:** `src/printsim/schema/printer.py:2037` and `src/printsim/kinematics/solvers.py:248`
  (`k_e = holding_torque_nm / rated_current_a`), used with RMS run current at
  `printer.py:2038-2045` and `solvers.py:269`.
- **Problem:** holding torque is two-phases-on, so `T_hold = √2·K_t·I_rated` and the per-phase EMF
  constant is `T_hold / (√2·I_rated)`. The code's EMF is √2 too high and its `I·R` and
  `ω_e·L·I` terms are √2 too low because they use RMS against the peak bus voltage. The smooth
  `eta` formula also sheds torque well below the corner.
- **Evidence:** numbers REVIEWER-RUN against a two-phase phasor model
  (`|I| ≤ √2·I_run`, `|V| ≤ V_bus`). Code/physical torque: 1.00 at 10 rpm, 0.87 at 500, 0.79 at
  700, 0.67 at 1000, 0.61 at 1500, 0.74 at 4000 rpm. Zero-speed limit and `1/ω` asymptote are
  correct. Code corner 814 rpm; consistent-convention corner about 950 rpm.
- **Caveat:** this compares against the ideal pull-out limit. Open-loop mid-band losses are real,
  so part of the gap may be intended conservatism (the 0.72 utilisation already covers some).
- **Effect:** 20–40% torque under-estimate from mid speed upward; feeds `motor_max_accel` and
  torque margin.
- **Fix:** `Kt_phase = T_hold / (√2·I_rated)` with peak current `√2·I_run`, and a piecewise curve
  (constant torque to the corner, then voltage-limited). Also propagate to `b_bemf_rot` in
  `mechatronics.py:476,484` (which inherits `k_e²` = 2× error) and check `solvers.py:254` (which
  applies a 3-phase `1.12 * v_bus` SVPWM boost to 2-phase dual-H-bridge `foc_servo` steppers).

### B-05 — Motor max velocity is a hard corner-speed cut-off on an axial basis
- **Where:** `src/printsim/kinematics/solvers.py:266-273`
  (`omega_m = v_m_s / r_p`; `if v_req > v_bus_eff: return False`).
- **Problem:** (a) crossing `V_bus` is where torque starts falling as `1/ω`, not where motion
  stops; the torque-reserve branch never binds, so the result is just the corner speed.
  (b) `ω` uses axial belt speed, while the reserve torque in the same function and `max_rpm` at
  `:447` use the CoreXY diagonal (√2).
- **Evidence:** numbers REVIEWER-RUN. Default LDO-2504 at 24 V: solver returns 542.6 mm/s, exactly
  the gate speed, where available/sf torque is still 0.104 N·m against 0.0144 needed.
  corexy_voron_style: configured 450 mm/s means 636 mm/s diagonal belt speed against a reported
  ceiling of 520, yet the evaluator warning (`max_velocity > 1.05 × ceiling`) does not fire.
- **Fix:** drop the hard gate and solve `T_avail(ω)/sf ≥ T_required` with the correct diagonal
  factor; or rename the field to a corner speed and divide by √2 for CoreXY.

### B-06 — CoreXY motor-limited acceleration is conservative and mislabelled
- **Where:** `src/printsim/kinematics/solvers.py:465-475` and `:506-512`.
- **Problem:** with `A = x + y`, `B = x − y`, `F_A = (F_x + F_y)/2`. The 45° effective mass is
  `(m_x + m_y)/2`, and the true worst direction gives
  `a_max = T / (sqrt(M_x² + M_y²)·r/2)` with `M = m + 2J/r²`. The code applies the diagonal share
  to `m_y` alone. The fields named `motor_max_accel_x` / `_y` are diagonal-share values, not axis
  capabilities.
- **Evidence:** numbers REVIEWER-RUN (voron_style, `m_x` 0.451, `m_y` 1.056). Exact: pure X
  50 102; pure Y 28 315; 45° 24 912; worst 24 077 mm/s² at 59°. Code: x 34 497; y 19 496; min
  19 496. Code/exact worst = 0.81; the x and y fields are 0.69 of the true axis values.
- **Caveat:** `test_m1` pins the current `t_req_y` expression — a deliberate conservative choice,
  19% low (bounded by √2).
- **Fix:** use the exact worst-direction expression (`r/2` with `M = m + 2J/r²` for 2WD; `r/4`
  with `M = m + 4J/r²` for AWD) and report true per-axis values; update `test_m1` deliberately.
  Apply the same fix to `belt_max_accel_mm_s2` (`solvers.py:531-535`), which inherits the identical
  `m_y`-only diagonal split.

### B-07 — Filament specific heat is on mixed bases
- **Where:** `src/printsim/thermal/filaments.py:68-71` (PLA k = 0.13, cp = 1800), `:88-90`
  (PETG 0.20 / 1450), `:108-110` (ABS 0.18 / 1400), ASA and PA12-CF similar; consumed at
  `src/printsim/thermal/hotend.py:462-470`.
- **Problem:** the Graetz formula is right but linear in `α = k/(ρ·cp)`. PLA uses a melt-averaged
  cp; ABS, PETG and ASA use room-temperature solid cp (**DATASHEET-VERIFIED** via DSC references:
  melt-state cp at 200–240 °C is ~2000–2300 for PLA, ~1800–2100 for PETG, and ~1900–2200 J/kg·K for
  ABS). Note that mixed `cp` explains ~30% of the ABS/PETG inflation; higher catalog `k`
  (`0.18–0.20` vs `0.13`), lower `rho`, and wider `T_print − T_core` drive the remainder (fixing
  `cp` alone still leaves ABS ~1.7× PLA). The `C_core = 3.1` calibration and the tests cover PLA
  only.
- **Evidence:** REVIEWER-RUN on the default hotend (16 mm melt zone): PLA 21.7, PETG 42.6,
  ABS 53.5, ASA 53.6, PA12-CF 88.7 mm³/s (the last capped by pressure at 51.9). α is 5.8e-8 for
  PLA against 1.24e-7 for ABS. Reference ranking (FROM-MEMORY, medium-high confidence): on the
  same hotend ABS ≈ PLA, PETG < PLA, PA-CF much lower.
- **Effect:** `max_volumetric_flow_mm3_s`, flow-limited speed and the thermal score are about
  2–2.5× too high for every non-PLA filament.
- **Fix:** put cp on one temperature-averaged basis and calibrate `C_core` per filament, or add a
  per-filament melt-flow factor; add a cross-filament ranking test.

### B-08 — Bracket wall thickness is quantised to whole voxels
- **Where:** `src/printsim/fea/bracket_designer.py:159-199`
  (`w_eff = max(w, hx*1.05, hy*1.05)`; `grid |= Y <= w_eff` centre-in test; same pattern for
  ribs/flanges at `:217`, `:231-247`, `:283`) and `src/printsim/fea/superelement.py:643-665`
  (`h_mm = clip(h_vol, max(2.0, min_dim/6), max(3.0, min_dim/2.5))`).
- **Problem:** a wall of thickness `w` is represented by however many voxel centres fall inside
  it, so thickness snaps to multiples of the pitch. Bending stiffness goes as `t³`, so the
  response is a staircase in the design variable.
- **Evidence:** REPRODUCED (`corner_gusset`, `aluminum_6061_t6`, no rib/hole/fillet, Hex8):

  | Wall (mm) | Stiffness (N/mm) | Volume (cm³) | Max von Mises (MPa) |
  |---|---|---|---|
  | 4.9 | 484 | 6.08 | 17.22 |
  | 5.0 | 1613 | 8.88 | 9.54 |
  | 6.0 | 1613 | 8.88 | 9.54 |
  | 6.9 | 1613 | 8.88 | 9.54 |
  | 7.0 | 3930 | 11.52 | 5.92 |

  Reviewer run: Tet10 gives 801 and 854 N/mm at 4.9 / 5.0 mm. Superelement at its default
  (`target_elements = 380`, gusset 40/20/6/5): pitch 4.44 mm, so the 6 mm wall is one element;
  mass 20.27 g vs ~25.1 g analytic (−19%); port `k_x` 2.01e6 N/m vs 2.75e6 at 1 mm pitch (−27%),
  `k_z` 1.54e6 vs 3.14e6 (−51%). Convergence is non-monotonic (2.01, 3.54, 2.65, 3.00, 2.75 e6
  for pitch 4.44, 3.33, 2.0, 1.33, 1.0 mm). `target_elements` above ~3000 has no effect because
  of the `min_dim/6` floor.
- **Effect:** `design_and_evaluate_bracket` (Hex8, meant for agent optimisation loops) gives zero
  gradient then 2–3× jumps in stiffness, mass and safety factor. The default superelement feeds
  `/api/brackets/inject-evaluate` (`api/server.py:811-818`), so injected bracket stiffness is
  roughly 25–50% off depending on direction.
- **Fix:** align grid planes with feature planes (per-axis `hx = w / round(w / h_target)`, or a
  rectilinear grid with a few `Ke` size classes) rather than partial-volume E/ρ scaling (which
  distorts `t³` bending on 1–2 voxel walls); loosen the `min_dim/6` floor; for optimisation loops
  default to Tet10 or snap parameters and report the realised thickness.

### B-09 — Stress recovered only at element centroid / mean
- **Where:** `src/printsim/fea/solid_fem.py:437-448` (`DB = D @ B_center`);
  `src/printsim/fea/tet_fem.py:372-388` (`sigma_elem = np.mean(sigma_qp, axis=2)`).
- **Problem:** bending stress peaks on the surface; a centroid value under-reads by at least
  `(1 − 1/n_through_thickness)`, plus half an element back from the root. For Tet10 the stress is
  linear in the element and the mean throws away the surface value.
- **Evidence:** numbers REVIEWER-RUN. `cantilever_bar` preset (20×4×4): max von Mises 6.92 MPa vs
  `6PL/bh²` = 10.42 MPa (ratio 0.665); 10×2×2: 0.386; 40×8×8: 0.81. Corner gusset w = 6: Hex8
  default 9.54 MPa, SF 28.9; at 0.667 mm 16.9 MPa, SF 16.3; nominal beam root stress 17.0 MPa;
  Tet10 default 12.6 MPa, SF 21.9.
- **Effect:** `safety_factor` and `failure_mode` optimistic by about 1.5–1.8× for Hex8 at default
  resolution and about 1.35× for Tet10; `max_z_tensile_mpa` (FDM delamination check) has the same
  bias.
- **Fix:** evaluate `D·B` at the 8 Gauss points or element corners and take the max, or use
  nodal-averaged / SPR recovery; for Tet10 use vertex or quadrature-point values without
  averaging. A clamped re-entrant corner is singular, so a fine-mesh max diverges — a
  nodal-averaged value is the usual compromise.

### B-10 — Hex8 is fully integrated with no shear-locking remedy
- **Where:** `src/printsim/fea/solid_fem.py:180-195`.
- **Evidence:** REVIEWER-RUN. Tip deflection FE/Timoshenko, 60×12×12 bar: 5×1×1 mesh = 0.625,
  10×2×2 = 0.852, 20×4×4 = 0.951, 40×8×8 = 0.982. 40×20×6 mm wall in bending: 1 element through
  thickness 0.664, 2 elements 0.72–0.83, 3 elements 0.88, 6 elements 0.95. The element itself is
  correct (patch test exact, 6 rigid-body modes, mass exact).
- **Effect:** voxelised STL parts and the default superelement have 1–2 elements through walls,
  so 20–50% over-stiff. In the superelement this partly cancels the under-thickness error of
  B-08, which is why its results look plausible but do not converge.
- **Fix:** incompatible modes (Wilson–Taylor) or EAS; `Ke` is computed once per brick size so cost
  is nil. **Fix B-08 and B-10 together** — fixing one alone removes the accidental cancellation.

### B-11 — 25 mm gyration radius for every lumped mass, including the bed
- **Where:** `src/printsim/fea/beam3d.py:248`
  (`r_gyr = 0.007 if node.role == "nozzle" else 0.025`), same constant at
  `src/printsim/fea/modal.py:782`.
- **Problem:** the whole bed mass sits on one node; a 300 mm plate has `r_gyr` ≈ 87 mm (tilt) and
  ≈ 122 mm (yaw), so its rotary inertia is 12–24× too small.
- **Evidence:** numbers REVIEWER-RUN (what-if with `m·b²/12`, MAC-matched). Bed-rotation modes
  move: vzbot 129.4 → 114.0 Hz (−12%), bedslinger 150.4 → 147.5, doomcube 220.5 → 213.5;
  frame/gantry modes unchanged. Through secondary-mode selection it also moved recommended X
  accel on doomcube (76 600 → 61 400) and hyper_corexy (53 500 → 42 900).
- **Fix:** per-node inertia tensor (plate formula for the bed, box estimate for toolhead and
  motors). Keep `sensitivity.py` in step (A-15).

### B-12 — Hertz row factor is 2× high for 4-row carriages
- **Where:** `src/printsim/fea/components.py:121-137` (`row_factor = 0.5 * n_rows`).
- **Problem:** each ball has two contacts in series (`k_n/2`). For 2-row Gothic arch the second
  loaded diagonal doubles it back, so `n_b·k_n` is right. For 4-row circular-arc (HGH) there is
  one diagonal per ball: `4·n_b·(k_n/2)·sin²45° = n_b·k_n`, not `2·n_b·k_n`. `k_skirt` inherits
  the same factor. LMxUU bushings reuse the path with groove conformity `f = 0.525`, but a ball
  on a convex shaft has `R_e` ≈ 0.73 mm vs 3.6 mm assumed (another ~1.7×).
- **Evidence:** **DATASHEET-VERIFIED** against HIWIN HG catalog. Computed outputs: hgh15 Z1 = 572
  (C) / 786 (H) N/µm, Z0 = 413 / 568; HIWIN HG15C datasheet radial stiffness is **Z0 = 196**,
  **ZA = 365**, **ZB = 483 N/µm** (code Z0 = 413 is 2.1× datasheet). mgn12H Z1 = 231 N/µm.
- **Effect:** HGH15 and rod-bushing carriage stiffness about 2× and 3× high. No shipped example YAML
  uses them, though `builder.py:1333` calls this helper on `gantry.x_rail_profile` for every
  non-delta spec, so any custom spec using `hgh15_rail` or `steel_rod_*` on X is directly affected.
- **Fix:** row factor `n_rows / 4` for 2-point-contact rows; separate contact geometry for
  bushings. Check a HIWIN rigidity table first.

### B-13 — Taco-bow model: unit-ambiguous knob, no buckling threshold
- **Where:** `src/printsim/fea/components.py:400-425` and `BED_MOUNT_CATALOG`
  `k_restraint_thermal`.
- **Problem:** `arch_fraction = k_restraint / (k_restraint + k_plate_taco)` compares an
  unsuffixed catalog number (8, 22, 8000) with an out-of-plane plate stiffness in N/m
  (2e5–1.4e7). 8000 N/m for a "rigid 4-pt" bolted mount is not physical, so it is a calibration
  constant, and the field breaks the unit-suffix convention. The elastica amplitude is applied to
  all excess expansion, with no Euler critical strain.
- **Evidence:** numbers REVIEWER-RUN, physics REASONED. `rigid_4pt`, 12 mm plate, 60 °C: 48 µm
  "buckling" reported although excess expansion is 44 µm vs 583 µm critical shortening; 8 mm at
  110 °C: 239 µm with 321 vs 259 µm.
- **Fix:** suffix the field; compute restraint force from series(mount lateral k, plate EA/L);
  below `P_cr` use eccentric-load bow with `1/(1 − P/P_cr)`; above it use only the excess beyond
  `ε_cr`.

### B-14 — Feet rocking penalty is not a series-compliance term
- **Where:** `src/printsim/fea/modal.py:1484-1490`
  `pen = 0.052 * (m/M)^1.5 * m (2π·45)² / k_feet * damp_scale`, then
  `struct = struct_int / sqrt(1 + pen)`.
- **Problem:** a series term would scale with `f_int²`, not a fixed 45 Hz; damping is used to
  scale a frequency. `k_feet`, `z_cog` and the `K_θ` lever arms are correct.
- **Evidence:** REVIEWER-RUN. voron_style `rubber_feet`: code lowers structural X 59.8 → 56.6 Hz;
  the FE mode list (which already contains the feet springs) replaces the clamped 40.8 Hz racking
  mode with a 22.9 Hz rocking mode and internal modes at 73.9 / 98.4 Hz. ratrig: 57.9 Hz racking
  mode disappears, internal X modes at 115.8 / 146.8 Hz, code reports 82.4.
- **Effect:** sign and size of the feet effect are heuristic (−5% to −28% across feet types).
  Only active when `feet_type != rigid_bolted`; no example uses it.
- **Fix:** take frequencies from the feet-sprung FE model, weighting modes by nozzle-to-bed
  receptance.
- **Status (2026-11-26):** resolved. The series rocking-compliance term is gone; mount rigid-body
  modes now couple to each drive axis through their FE modal receptance (inertia relief of the
  static compliance plus two-body reduced mass, `solve_mount_coupled_axis` in `fea/modal.py`).
  Compliant mounts move the effective frequency by a few percent, upward when the frame recoils
  as a free body. See `docs/physics/07_mounting_and_belt_refinements.md`.

### B-15 — Stepper ballbar "radial lag" is ~90% a hard-coded 11 ms
- **Where:** `src/printsim/gcode/ballbar.py:388-390`
  (`tau_eff = tau_e + 0.011; omega_track = 1.0 / tau_eff`); `:386` for closed-loop
  (`max(pos_bw * 1.25, 22.0)` Hz).
- **Problem:** an open-loop stepper has no servo following error. The commanded field is followed
  to within the load angle, already in the plant as `k_em`. A spring-driven mass on a circle
  below resonance grows the radius by `R(ω/ω_n)²`; it does not shrink. L/R (1.25 ms) is
  defensible as voltage-mode current lag; the extra 11 ms has no Klipper counterpart.
- **Evidence:** numbers REVIEWER-RUN (voron, open loop, 120 mm/s): plant alone +1.64 µm
  (outward); pre-filter alone (τ = 12.2 ms) −21.60 µm; simulated −24.22 µm. Bedslinger:
  +1.54 / −23.39 / −24.23 µm.
- **Caveat:** `tests/test_phase2_mechatronics_ballbar.py` asserts `M_SE < 0` scaling with v², and
  the code comment says the filter exists to produce that. Deliberate calibration fudge. Shaper
  smoothing alone (about −3.6 µm here) may satisfy the sign assertion — not tested.
- **Effect:** `mean_radial_lag_um` for steppers is essentially `−v²τ²/(2R)` with τ ≈ 12 ms,
  independent of the machine design. A design agent cannot improve it by changing hardware.
- **Fix:** drop the 11 ms constant (keep L/R at most), let shaper smoothing plus plant compliance
  produce the radius error, and document any remaining empirical term as a named, cited
  parameter. Note that `closed_loop_stepper` (`ballbar.py:386` + `mechatronics.py:464`) also
  double-counts tracking lag like FOC (A-14).

### B-16 — Simulator "ringing severity" is not a ringing model
- **Where:** `src/printsim/gcode/simulator.py:279-287`
  `ringing_sev = max(0.0, accels[i] / max(allow_a, 200.0) − 0.85) * (0.45 + 0.55 * corner_factor)`
  with `allow_a` from `modal.shaper_*.max_accel_mm_s2`.
- **Problem:** Klipper's shaper max accel is a smoothing limit (`TARGET_SMOOTHING = 0.12`), not a
  ringing limit. With a shaper on, exceeding it rounds corners; it does not ring more. The
  expression ignores resonance frequency, damping, the actual velocity change at the corner and
  move length, and uses the configured accel even on moves that never accelerate.
- **Evidence:** REASONED. Physical form: residual amplitude ≈ `(a/ω_n²) · V_shaper(f_n, ζ)`, up to
  2× depending on ramp timing; wavelength `v/f`; decay length `v/(ζ ω_n)`.
- **Effect:** `ringing_segments`, `max_ringing_severity` and 30 points of `print_quality_score`
  follow accel/limit only.
- **Fix:** per junction compute Δv, then bound residual amplitude by
  `min(Δv / ω_n, a / ω_n²) · V_shaper(f_n, ζ)` in µm (pure `Δv / ω_n` over-predicts when the ramp
  exceeds `T_n / 2`), and threshold on µm. Report smoothing as a separate defect class.

### B-17 — Shaper calibration is close to Klipper, not exact
- **Where:** `src/printsim/fea/klipper_shaper.py:587` (one test damping ratio, equal to the
  shaper's own), `:595-603` (takes minimum score directly), `:729-730` (AUTO = lowest score with
  vibrations ≤ 6%), `:22` (no ZVD), `:431-432` (floor of 100).
- **What differs (**DATASHEET-VERIFIED** against upstream Klipper `shaper_calibrate.py`):** Klipper
  pessimises vibrations over `TEST_DAMPING_RATIOS = [0.075, 0.1, 0.15]`; picks the lowest-vibration
  frequency and then the best score within 1.1× of that; its cross-shaper rule is "20% better score,
  or 5% score and 10% smoothing"; it includes ZVD; and it returns max accel 0 when smoothing cannot
  be met.
- **Evidence:** REVIEWER-RUN. Across 28 one- and two-peak synthetic PSDs the recommended shaper
  name matched the reference 28/28. Repo frequency 1–2% higher, max accel 2–4% higher. ZV
  vibrations reported as 0.00–0.01% vs 0.4–0.6%.
- **Effect:** small on clean synthetic PSDs; on real noisy PSDs narrow shapers look better than
  Klipper would rate them.
- **Fix:** take the max over the three test damping ratios, port the two selection rules, add
  ZVD. Otherwise soften the "exact" wording in the docstring.
- **Update 2026-11-30:** the pessimisation and the two selection rules were already in place. The
  "AUTO" pick reproduced Klipper from before commit c339bb0c (on master 2025-11-21), mixed with c339bb0c's
  `+0.0005` frequency-choice slack. It now follows `kinematics.shaper_firmware`:
  - `klipper` (default) is c339bb0c, which adds a frequency hand-over and a ZV hand-over at 10 % less
    vibration;
  - `klipper_legacy` is the rule before it, with its exact `1.1x` frequency choice;
  - `kalico` is Kalico main: step-response vibration estimate, frequency-weighted threshold, its
    own score and smoothing, no plain ZV. Its six polynomial smoothers (`KALICO_SMOOTH_*`) and its
    own EI / 2HUMP_EI were added later the same day. Upstream Kalico (bleeding-edge-v2) has had
    this calibration since 2026-11-02; before that it ran Klipper's legacy code (fb200af0), so the
    shaper benchmark evaluates earlier Kalico rows under `klipper_legacy` (`kalico_pre_2026_11`).
  The Kalico port was checked against Kalico's own `find_best_shaper`: picks 10/10 with Kalico's
  default list (a smoother on all ten) and 10/10 with the classic list; smoother fits agree to
  1e-12, classic fits within 0.18 Hz and 0.01 pp. Shaper-type agreement with 74 measured axes went from 36 to 63, with
  matched-type MAPE unchanged. ZVD is still left out of the automatic list, as Klipper's
  `AUTOTUNE_SHAPERS` does. `docs/physics/02_modal_adjoint_shaper.md` §4.4.
- **Update 2026-11-30 (EI family):** Klipper redefined EI, 2HUMP_EI and 3HUMP_EI as damping-polynomial
  fits on 2025-09-22 (5da026a337; a missing comma in 3HUMP_EI's table until 0d1445a723, 2026-03-31),
  so the `klipper` rule's closed-form fits were 4.4 / 12.1 / 17.1 Hz off Klipper's own code. They now
  follow `kinematics.shaper_ei_defs` (`auto`: polynomials under `klipper` and `kalico`, closed forms
  under `klipper_legacy`). Checked against four Klipper builds and two Kalico builds: every EI-family
  fit within PrintSim's 0.25 Hz grid, and exact with `max_smoothing`. The code that simulates the
  chosen shaper then took the same definition: G-code ringing and smoothing, the ballbar, the VFA
  sweep and the active-damping step response had used the closed forms under every rule
  (`tests/test_shaper_ei_defs_simulation.py`).

### B-18 — Synthetic PSD secondary-mode weighting
- **Where:** `src/printsim/fea/klipper_shaper.py:481-485`
  `stiffness_atten = min(1.0, (f_primary / mode_freq_hz) ** 2)`;
  `weight = participation² * 0.45 * stiffness_atten`.
- **Problem:** in a Klipper sweep the excitation acceleration is ∝ f, so resonant acceleration
  PSD scales as `p²Q²f²`, or as `f` after Klipper's `1/f` normalisation. Higher modes are
  amplified, not attenuated by `1/f²`. The `1/f²` weighting is reasonable for displacement, but
  this PSD is fed to the Klipper scorer and overlaid on measured ADXL data.
- **Evidence:** REASONED. For `f2/f1 = 1.5` the relative secondary height differs by about
  `1.5³/0.45` ≈ 7×. The 0.45 is a declared heuristic, so this may be partly intentional.
- **Effect:** AUTO on simulated PSDs leans toward ZV where a real machine would get MZV/EI;
  `spectral_correlation` is depressed for multi-mode machines.
- **Fix:** decide which quantity the synthetic PSD represents (acceleration divided by f, to
  match Klipper) and weight modes accordingly.
- **Status (2026-11-30): the shaper-type effect is mostly closed; the weights stay heuristic.**
  The quantity is settled: the graph stands for `psd_xyz` divided by frequency, and the secondary
  weight is linear in f/f1 (with a roll-off above 1.75 f1). The effect named above came mostly from
  what the graph lacked, not from how the secondaries were weighted. 17 of the 19 misses on rows
  measured on Klipper before c339bb0c were ZV picks on graphs with no secondary above Klipper's 5 %
  line. Six of the seven measured graphs with per-shaper vibrations or a CSV carry content the bare
  peak lacks, mostly above the main peak. Two changes (`fea/klipper_shaper.py`):
  - The modal solver now draws an unresolved upper mode: 1.4x the main frequency, 15 % as tall, at
    the main peak's damping (`UNRESOLVED_UPPER_MODE_RATIO` / `_HEIGHT`, `upper_mode_height`).
  - FE secondaries are capped at 25 % of the main peak, down from 85 % (`SECONDARY_PEAK_CAP`).
  Pre-change rows agree 26 of 34 under their rule (17 before) and recorded recommendations 22 of 36
  (18). Matched-type MAPE is 8.18 % (8.37 %), sweeps 21/21, and the legend vibrations of the 27 axes
  that record them are 3.24 pp RMS off (3.75). `docs/physics/02_modal_adjoint_shaper.md` §4.6; `tests/test_psd_upper_mode.py`.

### B-19 — MITC4 membrane locks in in-plane bending
- **Where:** `src/printsim/fea/shell_mitc4.py:198-205`, `:226` (plain fully integrated bilinear Q4
  membrane).
- **Evidence:** REVIEWER-RUN. Strip cantilever in in-plane bending, one element across the width,
  FE/beam tip deflection: aspect 1 = 0.674, aspect 2 = 0.379, aspect 3.3 = 0.186; 4 across =
  0.968. The open-centre brace builder (`geometry/builder.py:2767-2900`) meshes each ring leg
  with one element across the flange. **System impact is small:** swapping in a selectively
  reduced-integration membrane changed the fundamental by −0.0% to −0.4% on four examples, with
  and without `top_brace = cnc_halo_ring`. Perimeter-bolted panels work mostly in shear, which Q4
  represents exactly.
- **Fix:** incompatible-mode (QM6) or EAS membrane. Low priority.

### B-20 — Drilling stabilisation ~6 orders below a physical drilling stiffness
- **Where:** `src/printsim/fea/shell_mitc4.py:13` (`_ALPHA_DRILL = 1e-6`), `:228`.
- **Evidence:** REVIEWER-RUN. 3 mm Al plate, 8×8 mesh, clamped edges: a moment about the normal
  at the centre node sees 0.038 N·m/rad; the same moment as an in-plane force couple sees
  1.27e6 N·m/rad. Strain definition and frame invariance are correct.
- **Caveat:** fine as a pure singularity guard, but then the normal component of fastener
  `k_rot` and any beam torsion landing on an interior shell node carries essentially nothing.
- **Fix:** raise alpha to 1e-3…1e-2 (1-point integrated), or document that drilling is
  non-structural.

### B-21 — Frame nodes placed at outer dimensions
- **Where:** `src/printsim/geometry/builder.py:3249-3251` and `:3331-3392` (nodes at 0 and
  w / d / h).
- **Problem:** every span is one profile width too long (460 vs 440 mm for 2020; 9% for 4040).
  Bending stiffness scales as `1/L³`, so about 13% softer for 2020 and up to about 27% for 4040,
  roughly 6% lower frame frequencies. X-beam and rail mass is also taken over the full 460 mm.
- **Evidence:** REASONED. Conservative, undocumented.

### B-22 — Moving-mass bookkeeping
- **Evidence:** REASONED throughout.
- `src/printsim/geometry/_builder_bedslinger.py:48`, `:68-72`, `:202`:
  `gantry.carriage_mass_g` is lumped on the X-gantry Z-carriage nodes and also counted in
  `y_moving` as the bed carriage; `bkt_delta_kg` is added to both X and Y moving mass.
- `src/printsim/geometry/_builder_delta.py:246`, `:265-266`: moving mass is toolhead + 0.09 kg.
  The three tower carriages are excluded although they contribute roughly
  `1.5 · m_car · tan²θ` of horizontal inertia and are what the motors drive (ties into B-03).
- `src/printsim/geometry/builder.py:4237` adds a 0.04 kg belt allowance to X only;
  `engine/evaluator.py:668` then reports "Toolhead Total 451 g" where the toolhead is 411 g.


### B-23 — Pulley-wrap bending transition compliance 3× high (**Fixed 2026-11-29**)
- **Evidence:** REPRODUCED. Closed form, plus an independent numerical solve in
  `tests/test_belt_wrap_transition.py`.
- **Was:** `fea/components.py` `belt_effective_ea_n` added
  `c_wrap = n_tan * 0.375 * EI^1.5 / (R_eff^2 * T_reg^2.5)` per branch, with no derivation or source.
  - `n_tan = max(2 * idlers + 2, 4)` also counted the carriage clamp, where the belt runs straight.
  - One averaged `R_eff = max(0.5 (R_p + R_back + h), R_p + 0.75 h)` stood for every pulley.
- **Physics:** a belt with flexural rigidity `EI` under tension `T` leaves a pulley `λ = √(EI/T)`
  before the string tangent point (Kong & Parker 2005, J. Appl. Mech. 72:25-34: bending stiffness
  moves the departure points). Linearised on a frictionless pulley of cord-line radius `R`, its path
  exceeds the string path by `λ³ / (12 R²)`, so one transition adds `EI^1.5 / (8 R² T^2.5)`. The
  `3/8` is the free-span integral `λ³ / (4 R²)` with the string's own arc over the lift-off length
  not subtracted: 3× too large.
- **Fix:**
  - `belt_micromechanics.wrap_transition_compliance_m_per_n` gives one transition's compliance.
  - The belt graph lists one cord-line radius per real transition: two per wrapped idler, one at the
    drive, none at the clamp. Pitch radius on toothed pulleys; idler radius + `h − h_tooth − PLD` on
    back-side guides.
  - The numerical floor `T + 0.85 EI/R²` is kept and labelled unsourced.
- **Effect (43-machine shaper benchmark, held out):**
  - MAPE 8.72 → 8.42 %. Signed below 15 N −4.9 → −0.4 %; at ≥ 50 N +2.2 → +2.3 %. Sweeps 19/19.
  - The term's tension slope had carried the model's sensitivity at 6–10 N. The jeff.k Trident
    6.2 → 9.8 N pair fits worse: 1.144 / 1.150 → 1.077 / 1.087, against 1.132 / 1.206 measured.
- **Recorded expected failures (no band or target changed).** Each fails again if it comes back
  inside, or if it moves past its recorded limit.
  - `tests/test_belt_identification.py` `_trident_y_tension_ratio_in_band_or_recorded_miss`: Y
    hot/cold 1.078 against the 1.08 floor; regression below 1.065. Closed 2026-11-30: the joint /
    belt-cord damping calibration brings it to 1.083, so the plain band assertion is back.
  - `tests/test_belt_tension_and_shaper_physics.py` `_tension_drop_targets_or_recorded_miss`:
    Monolith AWD Y drops 11.3 / 37.2 Hz against uncited 12 / 40 Hz targets; regression below
    10.5 / 34.5 Hz. Since the 2026-11-30 joint / belt-cord damping calibration: 11.35 / 34.6 Hz
    (a better-damped drive swings less, so the 5 N belt is slack for less of the cycle); regression
    below 10.5 / 33.5 Hz.
  - FLSUN V400 X (D-11) now reads −19.97 %, 0.03 pp inside its ±20 % band. That is too close to the
    edge to rely on the same verdict on every platform, so it stays recorded until it is inside by
    more than 0.2 pp (`FLSUN_X_BAND_EDGE_MARGIN`).
  - The ADXL round-trip fixture perturbation was raised from 16 to 25 N. 16 N now shifts the
    synthetic peaks by 0.9 %, below the fitter's 3 % threshold. Its assertions are unchanged.
- **Open:** the belt's `EI` (the term scales as `EI^1.5`) is unmeasured. Per kit, it is not resolved
  which face of the belt meets each XY-joint and corner idler.

### B-24 — Kalico / FOC feature model far more optimistic than Kalico's own simulator (**Fixed 2026-11-30**)
- **Evidence:** REPRODUCED against Kalico's shaper calibrator and firmware-in-the-loop simulator
  (`scripts/sim_awd_corexy.py --machines`, `--damping`) and an ideal-motor check. Simulation only;
  nothing is hardware-verified.
- **Was** (2WD Monolith-style FOC build, recommended max accel 19,700 mm/s² with features off):
  - `smooth_flatness` 74,600 (3.8×): `klipper_shaper._fit_single_shaper` scored its smoothing and
    max accel on the bell the toolhead follows, every other shaper on the kernel sent to the motor.
    The belt takes the same `2/ω_b²` off the second moment of what the toolhead does for any kernel.
  - Its bed-spread derate was floored at 0.60 on a ±8-10% spread.
  - `notch_filter_hz: 80` 26,600 (+35%): the notch was carved out of the resonance PSD in `modal.py`
    and cascaded on the position command in `mechatronics.py` (the prefilter of finding M8).
  - `toolhead_imu_active_damping` 25,000 (+27%): PSD scaled by `(ζ_base/ζ_eff)²` against an undamped
    reference.
  - `pin_rotor_ff` 22,300 (+13%): motor stiffness ×3.5.
  - The Studio's "Load Kalico FOC Beta Stack" (single-zero flatness + LPV + pin-rotor + mode-space)
    read 101,200 (5.1×), with three of its four features not in the firmware.
- **Fix:** see [`physics/02_modal_adjoint_shaper.md` §4.3](physics/02_modal_adjoint_shaper.md).
  - Every kernel scored on the motor side; PrintSim now reproduces Kalico's calibrator ratios
    (`smooth_flatness` 1.32×, `_zvd` 0.66×, `_ei` 0.64× of `smooth_mzv`) to two decimals.
  - `smooth_flatness_zvd` and `smooth_flatness_ei` added. Inverse-model smoothers are fitted on their
    worst case over a ±12.3% belt-frequency spread and derated to ringing parity with the 5%
    tolerance (`min(1, 0.05 / V_worst)`).
  - Notch and IMU damping no longer change the recommended acceleration. Pin-rotor credits half the
    motor compliance (×2.0), inside the bound of removing it all.
  - `src/printsim/fea/kalico_features.py` records which features exist in the firmware; diagnostics,
    catalogs (`kalico_features`) and the Studio label the rest "not built".
- **Effect:** `smooth_flatness` 6,100; with LPV 19,100; `_zvd` 10,300; `_ei` 11,100; notch and IMU
  19,700; pin-rotor 21,600; old stack 20,800. Stock shapers and the measured-machine shaper
  benchmark are unchanged (no benchmark machine uses these features).
- **Open:**
  - The recommended acceleration ignores servo tracking error. In Kalico's simulator the
    position-loop bandwidth moves usable acceleration more than the smoother does (25 / 50 / 100 Hz:
    `smooth_mzv` 21,000 / 42,500 / 70,000, `smooth_flatness_zvd` 62,500 / 42,500 / 24,500). PrintSim
    states the dependence but has no servo-tracking acceleration limit. (Feedforward on two motors:
    the usable-acceleration figures now model the internal feedforward as a 0.8x penalty and the
    host table as following the command, B-26.)
  - The notch's in-loop cost (belt-mode damping 0.13 → 0.07, coupled mode about −7%) is modelled in the
    coupled servo loop since B-29 (it still does not change the recommended acceleration).
  - The ±12.3% spread is a constant in the stock path. The usable-acceleration figures take the
    workspace FRF map's spread by default (B-26).
  - `mode_space_torque_ff` (not built) still cuts cross-coupling 35% and ballbar friction 45%
    without a source.

### B-25 — Drive-peak damping does not fall with belt tension (**Partially addressed 2026-12-03**)
- **Evidence:** REPRODUCED. Measured damping ratios are mapped back through the measurement that printed them:
  Klipper's Kaiser-window Welch PSD, the end of the pulse test, and Shake&Tune's $P_{\max}/\sqrt2$ reader or
  PrintSim's half-power reader (`fea/psd_damping_reading.py`, checked against a time-domain run of the pulse
  test). `printsim shaper-benchmark` puts PrintSim's predicted PSD through the same window and test end
  before reading it (`predicted_damping_as_measured`, summary `damping`: over 21 axes MAPE 37.6 → 28.9 %,
  bias −35.5 → −24.6 %) and maps both sides back to the resonance (`<..>_damping_ratio_true`).
- **Found:**
  - Mapped back, over the 14 Shake&Tune and Achilles X axes the measured mean is 0.075 and PrintSim's
    0.052; over all 20 invertible axes 0.077 against 0.049.
  - The stock Voron 2.4 and Trident builds at about 9 N on 6 mm belts are wider on 10 of 11 axes, by up to
    2.8× (bsmt Y 0.136 against 0.049), worst on Y. Nef (56.7 N) and Tridentbert (17.8 N recorded) match or
    sit below PrintSim.
  - PrintSim's drive damping barely moves with tension: 0.057 → 0.045 from 5 to 72 N on richardjm's Y. Every
    same-machine tension sweep in the evidence falls with tension (LH, CloakedWayne GT3 89 → 200 N, Eddie
    the Engineer).
  - The flat `÷ 0.644` correction (the bare-peak table of physics §4.6) overstates a Shake&Tune reading at low frequency: 0.043 at
    40 Hz means 0.050, not 0.067.
- **Ruled out:**
  - the motor term (it correlates negatively with the excess);
  - rail Coulomb friction (the exact response is narrower than its linearization);
  - belt slack and the transverse span (the full belt ODE reads 0.068 on bsmt Y);
  - Klipper's test excitation. 16b4b6b3 moved `accel_per_hz` 75 → 60 and added a sweep, and
    `coulomb_friction_damping_ratio` still assumes 75 without one, but the two nearly cancel (±0.003 in ζ).
- **Not done:**
  - The only measured belt-span damping (automotive belts at 185–309 N: Manin et al. 2003, ζ ≈ 0.016;
    Ferreira da Silva 2018, ζ 0.0142) is a third of the assumed cord value, and using it costs shaper-type
    agreement (26 → 23 of 34).
  - No source measures belt damping against pretension, so no tension law was added. The joint and cord
    loss factors are calibrated to the overall level instead (below), which cannot give the trend. Details:
    [`physics/02_modal_adjoint_shaper.md` §4.6](physics/02_modal_adjoint_shaper.md).
- **Calibrated (2026-11-30):** bolted joints and panel fasteners η 0.078 → 0.30 and belt cords ×1.4
  (fibreglass 0.088 → 0.123), fitted to the mapped-back values of 18 axes (`physics/02` §1.2). Summary
  `damping`: bias −24.6 → −2.5 %, MAPE 28.9 → 26.6 %; mapped back over 20 axes PrintSim's mean is 0.068
  against the measured 0.077 (was 0.049). This moves the level, not the tension trend: the ~9 N builds
  are still wider on 8 of 13 axes, by up to 1.9× (bsmt Y 0.136 against 0.072), and Nef and Tridentbert
  Y now read 1.45–1.54× the measured value.
- **Tension-dependent cord/elastomer damping added (2026-12-03):** `fea/belt_micromechanics.py` and `fea/modal_damping.py` now scale belt longitudinal loss factor with tension so low-tension builds (~9 N) exhibit wider peaks that narrow monotonically with tension while preserving high-tension AWD accuracy. Against the 2026-12-01 baseline (`shaper_baseline.json`, 16 machines / 29 axes): damping MAPE improved 29.36% → 28.71% while signed bias moved −5.46% → −9.2% (predicted 0.031–0.079 vs measured 0.024–0.175); frequency benchmark overall MAPE rose +0.12 pp (8.39% → 8.51%, within the +0.3 pp gate; Formbot Voron 0.2 120 rows +1.5 / +3.1 pp).
- **Still open:** a free-decay measurement of 6 mm and 9 mm GT2 strands at 5–90 N, 30–150 Hz, is still needed to replace the fitted tension-damping constants with direct measurements. The test excitation could also follow the row's firmware (`accel_per_hz` and sweep).

### B-26 — Y-axis gaps behind the usable-acceleration figures (**Fixed 2026-11-30**)
- **Evidence:** REPRODUCED on `examples/voron_monolith_awd.yaml`.
  - **Modes at one position only.** The mode list was solved at one toolhead position, and the
    workspace FRF map carried one frequency per axis per grid point.
  - **No beam-yaw mode.** The FE locks each Y carriage to its rail in Y (1e9 N/m, standing in for the
    drive), so gantry racking could not appear at all.
  - **Wrong amplitude for a second mode.** A secondary mode's PSD participation is a residue ratio
    against the strongest structural mode, not against the axis mode. The toolhead pitch mode at
    126 Hz (17% Y compliance share) read as 22% of the Y belt mode's amplitude this way; its peak
    toolhead acceleration is 0.01% of the axis mode's (3.4% at the nozzle).
  - **Belt A/B mismatch.** `tension_mismatch_pct` reached the static preload and, weakly, the modal
    solve's X/Y coupling (belt A 529 vs B 515 N/mm at 30%), but not the workspace map: its
    cross-coupling and frequencies were the same at 0, 10 and 30%.
  - **Belt stiffness at large deflection** was not compared with the resonance test's.
- **Fix:** see [`physics/02_modal_adjoint_shaper.md` §4.3.1](physics/02_modal_adjoint_shaper.md).
  - `solve_modal_fea(..., modes_only=True)` at both X edges, and per-mode accelerance residues:
    `axis_mode_amplitudes` gives each mode's peak toolhead (and nozzle) acceleration relative to the
    axis mode, `m_eff A_k zeta_axis / zeta_k`.
  - `fea/gantry_racking.py`: rigid-gantry belt-branch model with motors, carriage yaw stiffness and the
    FE's beam / XY-joint yaw flexibility in series, over the workspace grid.
  - Belt A and B at the stiffness of their own tension in the workspace map and the racking model;
    0% reproduces the earlier numbers exactly (fixture test).
  - `large_deflection_shift` from the tension-dependent belt stiffness, added to the map's error.
- **Effect:** Monolith AWD Y: the earlier second-mode test (Kalico's 35% / 15% amplitude rule) passes
  at bed centre and both X edges; Kalico now judges by the mode's share of the nozzle's motion, which
  is not computed yet, so the pass is not a clean bill of health. Racking at
  1.62-1.92x the Y mode, toolhead share 0.06% at centre growing to 1.83% at the right edge. 30%
  mismatch: X/Y cross-coupling 1.8-2.1% along mid-Y (was 0), maximum 22.7% (was 21.4%).
  Large-deflection shift −0.05% to −0.32% at the usable accelerations. Stock numbers unchanged.
- **Open:** the racking model's beam is rigid (its flexibility enters only as one series spring);
  it has no damping of its own (equal to the belt mode's); no measured racking frequency to check it.
  The usable-acceleration figures are corner figures and an upper estimate: Kalico's fine-detail
  check (`sim_awd_corexy.py --paths`) holds less (nothing without a map, about 1.4-1.5x at ±5%, about
  2x at ±3%), and its two-mode share model caps the gain at about 1.5-1.9x when a second peak carries
  30% or more of the nozzle's motion. Neither is modelled here yet.

### B-28 — Workspace frequency map hops between modes on FOC AWD (**Fixed 2026-11-30**)
- **Evidence:** REPRODUCED. Seen in #41 work: the FOC AWD Y spread came out ±12.2 % and lowest at the corners.
  - **Mechanism.** `compute_workspace_frf_map` re-picked, at each grid point on its own, the mode with
    the largest corner-ringing weight per axis.
  - **What shares the weight.** With FOC on AWD CoreXY the servos are stiff and heavily damped
    ($\zeta$ 0.4-0.7). Off-centre, a motor-differential mode (motor pairs moving against each other,
    no nozzle motion at the centre) takes a growing share of the Y weight.
  - **Result.** The pick hopped between the two branches (`corexy_awd_300` front row 113 / 122 / 153 /
    122 / 113 Hz; `cw_fixed_gantry_300` and `monolith_sheet_metal_v2` 40-46 % left/right asymmetric).
    False "> 12 % corner drop" warnings fired on four FOC AWD examples.
  - **Not a veering.** Followed at 0.01 steps, both branches are continuous (step-to-step MAC
    0.999-1.000). They pass each other in $|\lambda|$ at different damping (0.44 vs 0.68). Open-loop
    maps are smooth (±3 %).
- **Fix:** see [`physics/03_kinematics_mechatronics_components.md` §3](physics/03_kinematics_mechatronics_components.md).
  - The bed-centre X and Y modes are followed to every grid point by eigenpair continuation
    (`_continue_eigenpairs`: MAC-matched shapes along the matrix path between neighbours, adaptive step).
  - Both mirror-symmetric walk orders run, and each axis keeps the smoother map.
  - A degenerate centre mode (a symmetric delta's X/Y pair) keeps the per-point pick.
- **Effect:**
  - Every open-loop, closed-loop, 2WD, Cartesian and delta map is bit-identical.
  - FOC AWD Y spread (`evaluate_printer` defaults, after #54): `corexy_awd_300` ±15.5 → ±11.9 %,
    `cw_fixed_gantry_300` ±22.1 → ±8.9 %, `monolith_sheet_metal_v2` ±20.1 → ±9.2 %, `voron_monolith_awd`
    ±12.3 → ±13.7 %. `doomcube_4040` X: ±16.8 → ±10.8 %.
  - On 13×13 grids the largest neighbour step falls from 25-49 % to 6-10 %, and the corner-drop
    warnings are gone.
  - The followed Y mode is lowest at the centre and rises toward the edges.
  - Usable acceleration (§4.3.1), Monolith AWD, FOC + host table, Y (after #54 and #55): the bed spread is
    ±12.30 → ±13.72 %.
    - No map: unchanged, stock 29,800, expected 24,300 (set by fine detail).
    - ±5 % map at PrintSim's spread: predicted 51,500 → 54,900, expected 40,500 → 43,000 (fine detail).
    - ±3 % map: predicted 66,800 → 70,300, expected 52,900 → 55,600.
    - The figures at Kalico's ±12.3 % are unchanged.
  - The shaper benchmark is unaffected (it does not compute the map).
- **Open:**
  - **Resolved by B-29 (2026-11-30):** the servo loop is closed around the rotor at the driver's 450 Hz
    velocity loop. FOC AWD Y belt mode ζ 0.11, spreads ±4.1-4.2 % (Monolith ±13.72 → ±4.22 %), the old
    per-point pick no longer hops and the Monolith's exceptional point is gone (13×13 largest step
    2.4 %). The text below describes the 120 Hz fixed-impedance model.
  - **The FOC spread is a property of the servo model.** The fixed servo impedance (M8: $b = m\omega_v$,
    $k = m\omega_v\omega_p$) has $\zeta = \tfrac12\sqrt{\omega_v/\omega_p} = 1.1$ at the default 120 / 25 Hz
    bandwidths. It leaves the centre Y belt mode at $\zeta$ 0.40 on AWD and 2WD (open loop 0.02-0.03;
    Kalico's simulator about 0.13, B-24). That damping is why motor-differential modes share the Y
    response at all.
    - A Klipper resonance test on the modelled FOC Monolith would find no resonance: the
      measured-acceleration spectrum $|H_{yy}|f$ has only a broad hump at 76-90 Hz, 2.5× its 15 Hz level.
      On open loop it is a sharp peak, 135-150×, within 0.5 % of the modal frequency.
    - Kalico's rotor-held belt estimate gives about ±4.4 %.
    - Until the servo model is checked against Kalico's simulator, the FOC AWD workspace spread
      (±13.7 % on the Monolith) should not be read as a belt-frequency spread.
    - The exceptional point below does not inflate it: the extremes are the centre (122.0 Hz) and the
      right edge at v = 0.725 (160.8 Hz), and dropping the two points beside it leaves ±13.72 %.
  - **The Monolith's exceptional point.** On `voron_monolith_awd` with FOC, two damped Y modes coalesce
    at about $(u, v) = (0.44, 0.055)$: the eigenvalues come within 5.9 Hz, and tracking round a loop
    that encloses the point swaps the branches. No continuous single-mode map exists there; the
    chosen walk leaves a 10 % step at the front-edge centre (141 against 155 Hz).
  - **The heavily damped mode is not in the map.** Off-centre it carries most of the Y ringing weight
    (Monolith corners: 107 Hz, $\zeta$ 0.69, weight 7.9 against 1.9 for the followed belt mode). It
    is not a second-mode candidate in the share check either.
  - **Delta maps** still hop between the rotating X/Y pair (31-66 % steps on 5×5 grids).

---

## 5. Group C — scoring and optimizer


### B-27 — Usable acceleration scored on corners only (**Fixed 2026-11-30**)
- **Evidence:** REPRODUCED. Kalico's fine-detail check (`sim_awd_corexy.py --paths`) holds less than the
  calibrator's corner rule and its whole-chain run: nothing without a belt-frequency map, 1.38-1.50x at
  ±5%, 2.12x at ±3% on Monolith-class Y (±12.3% bed), against 1.9-2.0x and 2.5x on corners. PrintSim
  reported only the corner and whole-chain figures (#41 labelled them an upper estimate). Kalico also
  replaced its 35% / 15% second-mode amplitude test by a two-mode model in which the second mode's share
  of the nozzle's motion sets the loss, and asked how a belt tensioned cold moves when hot.
- **Fix:** see [`physics/02_modal_adjoint_shaper.md` §4.3.1](physics/02_modal_adjoint_shaper.md).
  - `fea/kalico_fine_detail.py`: the `--paths` check reimplemented (path errors equal Kalico's to
    1e-12 µm, cross-check test), Kalico's published tables interpolated on the default path, the check
    itself on request (`printsim evaluate --fine-detail`, MCP `check_kalico_fine_detail`). Expected =
    min(whole chain, fine detail), `expected_set_by`.
  - `fea/kalico_second_mode.py`: Kalico's two-mode share functions reimplemented (cross-check test);
    each FE mode's participation in the nozzle's motion (`ModeShape.nozzle_participation_xy`) and the
    racking mode's from its residue ratio; the share read from the two peak heights of the nozzle
    response at bed centre and both X edges, with the predicted second-peak height (divided and not
    divided by frequency). It lowers the fine-detail figure; the earlier amplitude rule is reported only.
  - `belt_heat_check`: axis-frequency shift of a belt tensioned at 22 °C and run at 60 / 85 °C, from
    PrintSim's thermal tension model and from a community pluck measurement's tension ratios.
- **Effect:** Monolith AWD Y at ±12.3%: expected 45,600 (±5%) and 53,200 (±3%) mm/s² from 30,400, set by
  fine detail (corner 56,400 / 72,900); 2WD 24,100 and 32,200 from 16,100. Kalico's tables reproduced
  within their ranges on the AWD preset (one 2WD entry, 50% share without a map, 1.0 against 0.62-0.88).
  Y second mode at the nozzle 3-8%; X 18-19% (206 Hz) and 52-58% (256 Hz, X edges). Heat: Y +0.49% /
  +0.65% at 60 / 85 °C (pluck ratios +0.60% / +0.76%); a cold map stays within ±3%. PrintSim's tension
  rise is 30-37% smaller than the pluck measurement's. Stock numbers unchanged.
- **Open:** the path check has an ideal motor and one belt mode (plus at most one second mode); the
  share's inertial load is the toolhead's, not the beam's; the drive's rotor-belt and A/B-mismatch modes
  carry no sign and are not candidates; the FE mode list stops below 2.2x on X; the belt teeth do not
  soften with temperature; the pluck reference is one uncontrolled measurement on an unknown belt.
### B-29 — FOC servo over-damped the belt mode (**Fixed 2026-11-30**)
- **Evidence:** REPRODUCED against Kalico's firmware-in-the-loop simulator (`scripts/sim_awd_corexy.py`,
  read-only) and the driver it vendors (andrewmcgr/tmc-4671 `tmc4671.py`). Simulation only.
  - PrintSim put each FOC servo on its rotor as a fixed spring and damper, `b = m_eff ω_v`, `k = b ω_p`,
    with `servo_vel_bw_hz` = 120 Hz. Kalico's cascade is the same P-position / P-velocity law on the
    rotor, but its simulator's velocity P (16 LSB/rpm, 1055 N·s/m per Ouroboros motor) is about 3x
    stiffer: an equivalent 370 Hz on its 0.5 kg plant, 530 Hz on the Monolith. The driver's own
    auto-tune default is `velocity_bandwidth` 450 Hz with the same rigid-body sizing
    (`ω_bw (J_m + J_L) / (n_p k_t)`), `current_bandwidth` 1200 Hz, `position_bandwidth` 100 Hz.
  - The belt mode sees the velocity gain as a damper in series with the belt (massless rotor:
    `ζ = sqrt(k m) / 2b`). At 120 Hz the damper sat near its optimum: Y belt mode ζ 0.28-0.45 on the
    FOC AWD examples, open loop 0.02-0.03, Kalico 0.13. That damping let a motor-differential mode share
    Y off-centre (the B-28 hopping) and spread the FOC AWD map ±11.7-22.1% (±8.9-13.8% followed).
  - Same analytic loop with Kalico's gains and lags: 118 Hz / ζ 0.142, 115.5 / 0.135 with its 1200 Hz
    torque LPF (Kalico: about 114 / 0.13). Notch (Q 2, −12 dB) at the tuned frequency: 103 Hz / 0.084
    and 121 Hz / 0.064 (Kalico's ring-down fit: about 107 Hz / 0.07).
- **Fix:** see [`physics/03_kinematics_mechatronics_components.md` §3](physics/03_kinematics_mechatronics_components.md) (finding M8).
  - `fea/mechatronics.py` `close_foc_servo_loop`: the cascade is closed around each rotor through the
    current loop (a first-order lag state at `servo_curr_bw_hz`) and, when `notch_filter_hz` is set, the
    `BIQUAD_T` notch on the torque command (2 states). The ad hoc `cos(atan(ω_v/ω_c))` cut in `b` is gone.
    DC gain stays `I`.
  - Defaults: `servo_vel_bw_hz` 120 → 450 Hz and `servo_curr_bw_hz` 1000 → 1200 Hz (the driver's);
    `servo_pos_bw_hz` stays 25 Hz (Kalico's simulator). Schema, API, WASM and Studio defaults follow.
  - `tests/test_foc_servo_loop.py`: closed-loop poles against the exact characteristic polynomial (with
    and without the notch), the rigid-belt P-P limit, the massless-rotor Maxwell limit, ζ falling to the
    belt's own as the velocity gain rises, Kalico's simulator reproduced, every example stable with unit
    DC gain.
- **Effect** (`foc_servo` at the defaults, after #54 and B-28; centre Y mode, 5x5 workspace map at
  `evaluate_printer` defaults, Y spread followed as in B-28; X in brackets):

  | Example | ζ before → after | Y spread before → after (X) |
  |---|---|---|
  | corexy_awd_300 | 0.367 → 0.111 | ±11.9% → ±4.2% (±5.8 → ±4.7%) |
  | cw_fixed_gantry_300 | 0.276 → 0.117 | ±8.9% → ±4.2% (±5.8 → ±4.9%) |
  | monolith_sheet_metal_v2 | 0.287 → 0.114 | ±9.2% → ±4.1% (±4.5 → ±4.3%) |
  | voron_monolith_awd | 0.396 → 0.111 | ±13.8% → ±4.2% (±6.5 → ±4.8%) |
  | doomcube_4040 | 0.449 → 0.117 | ±11.0% → ±4.1% (±10.9 → ±5.1%, corner drop 15.3 → 0) |

  - Before B-28 the per-point pick read ±15.5 / 22.1 / 20.2 / 11.7 / 11.0 % on these maps. It now gives
    the same grid as the followed mode: nothing hops (Monolith 13×13 largest neighbour step 2.4 %, the
    exceptional point gone). Kalico's rotor-held estimate of the Monolith spread is ±4.4 %.
  - Monolith AWD, FOC + host table, Y (stock 29,800 mm/s², unchanged), `evaluate_printer` defaults
    (fine detail interpolated): bed spread ±13.72 → ±4.22 %; no map 24,300 → 33,100 expected (predicted
    29,800 → 33,700); at PrintSim's spread a ±5 % map 43,000 → 33,100 (it adds nothing now) and a ±3 % map
    55,600 → 38,700. At Kalico's ±12.3 %: no map 24,300 → 25,600, ±5 % 40,500 → 41,700, ±3 % 52,900 →
    58,000 (the interpolation's second-mode ratio is read against the map's axis frequency).
    `--fine-detail` (path check): no map 29,800 → 33,100, ±3 % 59,600 → 37,200 at PrintSim's spread; the
    ±12.3 % figures (29,800 / 41,000 / 59,600) unchanged. 2WD (stock 15,700): ±2.69 → ±2.31 %, 19,100 →
    20,500. See [`physics/02` §4.3.1](physics/02_modal_adjoint_shaper.md).
  - A notch now costs belt-mode damping in the coupled model (2WD proxy at its Y peak: 74.4 Hz / 0.107 →
    63.5 Hz / 0.055). The recommended acceleration, stock shapers and the shaper benchmark are unchanged
    (no benchmark machine is FOC; the stock modal path does not use the servo model).
  - Cost: 4-12 controller states more per model; a 5x5 FOC map takes 59-84 ms (51-81 ms before).
- **Open:** no velocity-loop integrator (none in Kalico's simulator either) and no voltage saturation;
  the velocity-measurement filter (the driver's 3x `velocity_bandwidth` LPF) is not modelled; the
  default position bandwidth (25 Hz) is Kalico's simulator's, not the driver's 100 Hz, which lowers the
  Monolith AWD Y damping to 0.07. Nothing is measured on a FOC machine.

### B-30 — `kalico_usable_accel` anchoring bug & `belt_freq_map` ignored in stock shaper path (**Fixed 2026-12-01**)
- **Where:** `src/printsim/fea/kalico_usable_accel.py` (`axis_usable_accel`), `src/printsim/fea/modal.py` (`inverse_model_freq_spread_for_spec`), `src/printsim/engine/evaluator.py` (`_kalico_feature_diagnostics`).
- **Problem:**
  1. `axis_usable_accel` set `stock = float(rec.max_accel_mm_s2)` from whatever `input_shaper` the user selected. Selecting `smooth_flatness` (derated to ~10k) shrunk the entire `kalico_usable_accel` curve by ~3x; selecting `smooth_flatness_zvd` (20.6k, 0.66x) with `foc_ff_source: internal` (0.80x) double-penalized Y to 16,480 mm/s² instead of 0.80x of stock `MZV` (29,800 -> 23,840).
  2. `inverse_model_freq_spread_for_spec` only reduced `smooth_flatness`'s ±12.3% spread for unbuilt `lpv_workspace_scheduling`, ignoring built `belt_freq_map` (`belt_freq_map_residual_spread_pct`, default ±3.0%).
- **Fix (2026-12-01):**
  - `_resolve_stock_baseline` anchors `kalico_usable_accel` to the true stock auto baseline (`refit_axis_shapers(..., shaper_choice="auto")` when `shaper_choice != "auto"`, or fitted `KALICO_SMOOTH_MZV` for synthetic graphs), reporting `stock_shaper`/`stock_max_accel_mm_s2` distinct from `selected_shaper`/`selected_max_accel_mm_s2`.
  - `inverse_model_freq_spread_for_spec` honors built `belt_freq_map` for `SMOOTH_FLATNESS` (fixed-kernel `SMOOTH_FLATNESS_ZVD` and `SMOOTH_FLATNESS_EI` remain fixed unless unbuilt `lpv_workspace_scheduling` is on), and `_kalico_feature_diagnostics` recommends built `belt_freq_map` first.
  - Added per-axis `gain_ladder`, `potential_accel_mm_s2`, `potential_gain`, `potential_unlocked`, plain-English `limiting_reason` and `next_unlock` (all tagged `simulated, not hardware-verified`), surfaced through `usable_accel_summary`, CLI `evaluate`/`diagnose`/`compare`, MCP, and WASM.
  - Verified by `tests/test_kalico_usable_accel.py`, `tests/test_kalico_recalibration.py`, and `tests/test_wasm_dispatch.py`.

### B-31 — Bed spread ±12.3% left behind Kalico's ±5% default (**Fixed 2026-12-02**)
- **Where:** `src/printsim/fea/klipper_shaper.py` (`INVERSE_MODEL_FREQ_SPREAD`), `src/printsim/fea/kalico_usable_accel.py` (`DEFAULT_BED_SPREAD`), `src/printsim/schema/printer.py` (`belt_freq_bed_spread_pct`), `src/printsim/fea/kalico_fine_detail.py` (`interpolate_fine_detail_gain`), Studio `DesignGantrySection.tsx`.
- **Problem:** Kalico 710e9bb6 (2026-11-30) moved `shaper_defs.DEFAULT_INVERSE_MODEL_FREQ_SPREAD`, `usable_accel.DEFAULT_BED_SPREAD` and the simulator's `--freq-spread` from ±12.3% to ±5%: ±12.3% came from a belt-only estimate with shorter fixed runs, while PrintSim's own belt-branch model (motors and frame in series) gives a 300 mm CoreXY about ±3.5% AWD open-loop, ±4.4% AWD FOC rotor held, ±2% 2WD, ±5.5% belt only. PrintSim still scored inverse-model kernels over ±12.3%, defaulted `belt_freq_bed_spread_pct` to 12.3 and reported `kalico_default_spread` at ±12.3%, and its fine-detail interpolation had no ±5% rows (Kalico reran its tables at ±5% in 71ba412a).
- **Evidence:** REPRODUCED on Kalico's clean 100 Hz case: at ±5% PrintSim's rule now gives window 0.75 / 1.52x without a map, 0.65 / 1.96x at ±3%, 0.60 / 2.42x at ±2%, 0.60 / 2.90x at ±1% (Kalico 0.75 / 1.5x, 0.65 / 2.0x, 0.60 / 2.4x, 0.60 / 2.9x). The reimplemented `--paths` check gives the AWD preset 1.25 / 1.50 / 1.875x (Kalico 1.12-1.25 / 1.50-1.62 / 1.88-2.00x) and the second-mode rows within Kalico's ranges.
- **Fix (2026-12-02):** the three defaults are ±5% and kept equal (`test_bed_spread_defaults_agree_with_kalicos_five_percent`); the fine-detail tables gain Kalico's ±5% rows (`FINE_DETAIL_TABLE_BED_5`, `FINE_DETAIL_SECOND_MODE_TABLE_BED_5`) and the interpolation blends the ±5% and ±12.3% beds; text and Studio notes that called ±12.3% the bed default are reworded. Unchanged, as in Kalico: the kernels, the ±12.3% robustness bands of the double-zero kernel, and the 1D benchmark figures stated at ±12.3%. Tests whose point is a wide bed pass ±12.3% explicitly.
- **Effect:** single-zero `smooth_flatness` rings about 6% over ±5% and keeps about four fifths of its acceleration (was about a third); fitted `_zvd` / `_ei` move to about 0.76 / 0.81 of MZV (were 0.64 / 0.69); without a map the usable-acceleration figures now show a modest gain at Kalico's default. The real-machine shaper benchmark is byte-identical (stock shapers do not use the spread).
- **Open:** on the Monolith presets PrintSim's figures at ±5% sit below Kalico's (2WD Y: 1.08x without a map and 1.37x at ±3% against 1.26-1.30x and 1.70x) because PrintSim damps Monolith Y more (ζ about 0.064-0.073 against Kalico's 0.05); at ζ 0.05 the rule gives 1.27x and 1.65x. No measured bed map backs either spread.

### C-01 — "Deflection under acceleration" is mostly static gravity sag
- **Where:** `src/printsim/engine/evaluator.py:154`
  `defl_pen = min(45.0, static_fea.combined_max_deflection_um * 0.65)`; diagnostic at `:165-169`
  ("High peak deflection … under acceleration"); `src/printsim/engine/pareto.py:553` and `:590`
  (third objective). Source value: `src/printsim/fea/solver.py:455-483`
  (`u_base = u_grav + u_belt`, 3D norm of nozzle-to-bed displacement).
- **Problem:** `combined_max_deflection_um = |gravity + belt preload + inertial|`. Gravity sag
  (Z-belt stretch under gantry weight, bed settling on its mounts) is a constant offset removed
  by homing, QGL or Z-offset. Only the inertial part, and the variation of sag across XY, affects
  a print.
- **Evidence:** REPRODUCED on `corexy_voron_style.yaml`: combined 74.8 µm with accel components
  12.8 (X) / 22.9 (Y) µm at 8000 mm/s²; at 4000 mm/s² combined is still **69.4 µm** while the
  accel components halve to 6.4 / 11.4 µm. Reviewer run: gravity 65.1 µm; with
  `accel_override_mm_s2 = 1` combined is 65.5 µm. The penalty saturates at 69.2 µm, so the
  structural score is 31.9 for every max accel from 4000 to 18 000. Swapping only `z_drive` to
  `leadscrew_triple`: gravity 2.1 µm, structural 31.9 → 58.6, with near-identical dynamic
  stiffness. Pareto front: "Stiffest Nozzle" has 45.3 µm (gravity 45.2, accel 3.2 / 2.7);
  "Fastest Safe Accel" (AWD, 4040) has 78.0 µm (gravity 77.9, accel 0.9 / 2.4) — the dynamically
  stiffest design is ranked worse than baseline. `springs_4pt` beds show 364–383 µm, all spring
  settle.
- **Effect:** about 43 of the 45 deflection-penalty points on Voron-2.4-style machines (about 11
  composite points); the third Pareto axis and its "Stiffest Nozzle" label are mis-ranked.
- **Caveat:** the solver comment documents the combined envelope as intentional; the error is
  using it as an "under acceleration" metric.
- **Fix:** score and optimise on the inertial-only envelope
  (`max(accel_deflection_x_um, accel_deflection_y_um)` or the existing `u_xy_comb`) at a common
  reference acceleration, or on compliance/stiffness (`µm/g` or `1 / k_min`) — do **not** evaluate
  the Pareto `"Stiffest Nozzle"` objective at each candidate's own `safe_accel` (see A-10). Do not
  redefine `StaticFEAResult.combined_max_deflection_um` itself (pinned by
  `test_bed_structural_loop.py:158-163`); update `evaluator.py`, `pareto.py`, `mcp_server.py:146`,
  and `web/` (`MetricsPanel.tsx`, `BaselineCompareDrawer.tsx`) in step. Report gravity sag
  separately; if scored, score its peak-to-valley across XY (48.9 to 65.1 µm here). Reword the
  diagnostic. Replace the hard `min(45, …)` clamp with a smooth saturating function.

### C-02 — Composite score rises when the machine is derated
- **Where:** `src/printsim/engine/evaluator.py:1004-1006` (benchmark speeds
  `min(220, 0.65*max_velocity)` and `min(320, 0.85*max_velocity)`, not capped by hotend flow);
  `:962` (static FEA at configured `max_accel_mm_s2`); `:221` (torque margin at configured
  accel/velocity); `src/printsim/engine/optimizer.py:237-240` (`accel` mutation exposes this to
  the optimiser).
- **Problem:** the default benchmark asks for 320 mm/s × 0.42 × 0.25 mm = 33.6 mm³/s on a
  23.8 mm³/s hotend, then penalises the resulting under-extrusion, which a slicer's volumetric
  cap would prevent. The same 40 mm cube always breaches the minimum layer time (2.4 s per layer
  against 5.25 s), costing a flat 15 points; faster machines breach it more.
- **Evidence:** REPRODUCED: composite **62.7 → 66.7** at `max_accel_mm_s2 = 4000` and
  **62.7 → 66.6** at `max_velocity_mm_s = 300`. Reviewer run: print quality 66.5 → 85.0 at 4000;
  composite 67.1 at 2000; 33.5 of the 100 print-quality points on the example are lost to these
  two effects (18.5 flow + 15 cooling).
- **Effect:** 4–5 composite points; `optimize_design` can "improve" a printer by derating it.
- **Fix:** cap benchmark feedrates at `thermal.max_volumetric_flow / (w·h)`; run the benchmark at
  the achievable accel and velocity from `_compute_motion_limits`; reward print time. Scale the
  cube with the build volume or drop the layer-time term. Remove `accel` from the mutation pool,
  or treat it as an output.
- **Test idea:** composite must be non-increasing when only `max_accel_mm_s2` or
  `max_velocity_mm_s` is lowered below the achievable limits.

### C-03 — Bed "flatness" and "gravity sag" include rigid tilt and mount settlement
- **Where:** `src/printsim/fea/bed_plate_fem.py:514`
  (`gravity_sag_um = max(abs(z_gravity_um))`) and `:520-523` (only the mean anchor Z is
  subtracted before `total_flatness_error_um`, `mesh_bed_leveling_required`,
  `first_layer_risk`).
- **Evidence:** REVIEWER-RUN. CoreXY `leadscrew_single`, 300×300×8, 2.8 kg: total flatness
  1171.6 µm ("critical"); after best-fit plane removal 22.1 µm; front–rear tilt 1164.7 µm.
  235×235×4: 498 µm vs 33 µm. `springs_4pt`: `gravity_sag_um` 435 µm, of which plate
  peak-to-valley is 6.6 µm (the rest is `m·g/k` spring compression). `silicone_4pt`: 149–176 µm
  vs 6.6 µm.
- **Caveat:** `tests/test_bed_plate_fem.py:126`, `:154-155` assert these hierarchies — a
  deliberate definition. But static tilt/settlement is removed by tramming or Z-offset, and the
  evaluator prints it as "gravity sag" and as flatness risk (`evaluator.py:469-473`).
- **Fix:** report three quantities — mount settlement, rigid tilt, and plate flatness after plane
  removal — and drive `first_layer_risk` and mesh-levelling from the last.

### C-04 — `toolhead.internal_stiffness_n_per_mm` double-counted and silently remapped
- **Where:** `src/printsim/geometry/builder.py:1385-1389`
  (`k_int_scaled = 350e3 * ((k_raw/350)**1.90 if k_raw < 350 else k_raw/350)`), `:1395-1398` and
  `:1458-1462` (series with carriage plate and hotend). Schema:
  `src/printsim/schema/printer.py:2361-2366` describes the field as "Overall internal toolhead
  structural stiffness from linear carriage to nozzle tip … body, carriage plate, and hotend
  clamp".
- **Problem:** the builder treats the field as stage 2 (housing) only and adds stage 1 and
  stage 3 in series again. Below 350 N/mm the entered value is replaced by a power-law value, so
  the `_n_per_mm` number is not what is used.
- **Evidence:** numbers REVIEWER-RUN. Entered 350 gives carriage-to-nozzle 92.9 N/mm (stages
  173 / 350 / 469); FEM nozzle stiffness `kx` 132, `ky` 68 N/mm. Entered 175 gives body
  93.8 N/mm. Entered 5000 gives combined only 123 N/mm; recommended accel moves 7500 → 7800. With
  `body_construction` set (all `TOOLHEAD_PRESETS`) the field is ignored entirely, which makes the
  optimiser's writes (`optimizer.py:203`, `pareto.py:503`) no-ops for preset-based specs.
- **Caveat:** the builder docstring (`builder.py:1300-1307`) describes the 3-stage intent, so
  this may be a stale schema description rather than a coding slip.
- **Fix:** either rename/redefine the field as body-only stiffness and document the sub-350
  calibration, or honour it as the overall value and back out stages 1 and 3.

### C-05 — BOM mass, FEA mass and the two cost models are not reconciled
- **Where:** `src/printsim/geometry/bom.py:1826` total vs
  `src/printsim/geometry/builder.py:4342` `total_mass_kg`; `engine/evaluator.py:518` uses
  `assembly.estimated_material_cost_usd`; `engine/pareto.py:552` uses `bom.total_cost_usd`.
- **Evidence:** REVIEWER-RUN on the example. FEA mass 13.80 kg (equals the mass-matrix sum and
  gravity load / 9.80665) vs BOM 15.32 kg. Bare extrusions agree exactly (3.289 kg). Differences:
  rails FEA 1.89 kg vs BOM 1.03 kg (FEA uses full frame lengths, plus A-12); panels FEA 3.22 kg
  vs BOM 4.04 kg (front door missing from FEA); bed FEA 2.80 kg (`bed.mass_g`) vs BOM 2.66 kg
  (computed from plate volume); hotend BOM `block_mass_g + 48` = 61 g vs spec `hotend.mass_g`
  46 g (`bom.py:1469`); fasteners, Z gears and idlers (about 1.4 kg) are BOM-only. **Cost:**
  efficiency score sees $303, Pareto sees $1096 for the same printer.
- **Also:** BOM cut lengths equal FEA centreline lengths (460 mm horizontals and 500 mm columns),
  which overlap at the corners — about 0.2 kg over-count and a cut list that is not buildable as
  printed.
- **Fix:** one mass ledger feeding both; derive `bed.mass_g` from the plate when not overridden;
  use `hotend.mass_g` in the BOM; use BOM cost in the efficiency score.

### C-06 — Optimiser free upgrades and a weak time bonus
- **Where:** `src/printsim/engine/optimizer.py:193-196`, `:180-188`;
  `src/printsim/engine/pareto.py:490-492`.
- **Problem:** the optimiser can change toolhead mass and hotend melt zone / heater power with no
  mass, length, stiffness or meaningful cost consequence. The "speed" time bonus
  `max(0, 40 − 0.25 t)` is 0 for t ≥ 160 s and only 9/100 at the example's 146 s.
- **Evidence:** REVIEWER-RUN: a 14-iteration balanced run picked
  `hotend.melt=24.0mm/copper_c110` as best.
- **Fix:** tie melt length and power to hotend preset swaps; rescale the time bonus.

### C-07 — Pareto encoding does not reproduce the baseline
- **Where:** `src/printsim/engine/pareto.py:243-315` and `:373-522`.
- **Evidence:** REVIEWER-RUN: decoding the baseline's own gene vector changes the design (run
  current 1.45 → 1.2 A, hotend 17.5 mm / 50 W → 16 mm / 60 W; flow 23.8 → 21.7, accel
  7500 → 7200). REASONED: the toolhead preset gene (`:475-481`) copies mass and offsets but not
  `body_construction`, `z_probe_type` or `envelope_mm`; SBX/PM with rounding treats unordered
  categories as ordinal and gives end categories half weight.
- **Fix:** add an "as-baseline" option per gene, apply full presets, use categorical operators.

### C-08 — `est_hz_gain` extrapolates a log-derivative linearly
- **Where:** `src/printsim/fea/sensitivity.py:1307`
  (`est_hz_gain = 0.5 * eff_stiff_hz`, described as "+50% stiffness").
- **Problem:** `stiffness_sens` is `df/d(ln E)`. For +50% the first-order step is
  `ln(1.5) = 0.405`, and the frozen-mode Rayleigh bound is `f·(sqrt(1 + 0.5 s) − 1)`. If a member
  holds all strain energy the code gives 0.25 f vs 0.2247 f (11% high).
- **Evidence:** REASONED. Labelled "potential", so arguably intentional.
- **Fix:** use the Rayleigh expression or `ln(1.5)`. Reconcile the duplicate linear approximation
  at `fea/modal.py:845` (while `modal.py:980` uses Rayleigh compliance).

### C-09 — Smaller scoring inconsistencies
- Dynamics score uses the shaper accel uncapped by motor and belt limits
  (`engine/evaluator.py:217-220`); use `achievable_max_accel_mm_s2`.
- `flow_max_velocity_mm_s` assumes a 0.2 × 0.4 line; the benchmark uses 0.25 × 0.42.
- Low-frequency bed modes (12.6 Hz with `springs_4pt`) are reported as "frame natural frequency …
  outer frame racking" (`engine/evaluator.py:160-164`).
- Two stiffness definitions for brackets: `fea/bracket_designer.py:611` uses `F / max|u|`
  anywhere, `fea/solid_fem.py:469` uses `F / mean|u|` on loaded nodes (1612.9 vs 1623.4 N/mm on
  one case). Pick one, ideally displacement along the load direction.

---

## 6. Group D — catalog values checked against datasheets

D-01 through D-06 were verified against manufacturer datasheets / DSC / laminate references in the
2026-11-24 review pass; D-07–D-09 remain unverified.

| ID | Where | Current | Verified reference | Status | Notes |
|---|---|---|---|---|---|
| D-01 | `schema/printer.py:134` & `kinematics/solvers.py:431` | **Fixed:** decomposed into `ea_static_n` (`18.9 / 28.35 / 37.8 kN` Gates 2GT, later corrected to the Gates Table 6 values `16.9 / 25.5 / 34.0 kN` with the dynamic ratio fitted to controlled measurements, `2.0 → 1.85`; `80 kN` AT3 steel) × `dynamic_stiffening_factor` (`2.0` EPDM/fiberglass; `1.0` steel) + exact pulley-to-pulley free spans `(u_rel, v_rel)` | Gates 2M GT2: ~80 kN/in → **18.9 kN** linear static; Elatech AT3 10 mm `C_spez` = **80 kN** | **FIXED / DATASHEET-VERIFIED** | `gt2_9mm` dynamic EA (`56.7 kN`) sits strictly below steel-cord `at3_10mm` (`80 kN`); exact inner pulley-to-pulley spans `(W_p, D_p)` + Rayleigh rotor inertia on `k_motor` match Voron 2.4/Trident/Monolith/VzBot/Delta ADXL touchstones without inflating `EA`. |
| D-02 | `schema/materials.py:151-165` (`carbon_fiber_tube`, also `carbon_fiber_high_tg`) | "0/90 Roll-Wrapped", E = 115 GPa, G = 18 GPa | 0/90 CF/epoxy laminate effective `G_xy` ≈ **3.5–6.0 GPa** (4.0–5.5 GPa ply level); 18 GPa requires substantial ±45 content, pulling E to ~60–70 GPa | **DATASHEET-VERIFIED** | GJ of CF gantry beams over-stated about 3–4×; affects toolhead-offset twist modes. |
| D-03 | `schema/profiles.py:191-199` | MGN9 0.32, MGN15 0.92 kg/m | HIWIN MGN catalog: **MGN7 0.22, MGN9 0.38, MGN12 0.65, MGN15 1.06 kg/m** | **DATASHEET-VERIFIED** | MGN9 ~16% low, MGN15 ~13% low, MGN12 right. **Pinned by `tests/test_calibration_touchstones.py:33-44`.** Iy, Iz, J are still those of the full solid rectangle. |
| D-04 | `schema/profiles.py:107-110` | "Misumi HFS5-2020", A = 162 mm² (0.437 kg/m), I = 0.68 cm⁴ | Misumi HFS5-2020 datasheet: **0.50 kg/m, A = 183 mm², I = 0.742 cm⁴** | **DATASHEET-VERIFIED** | Area 11.5% low, mass 12.6% low, I 8.4% low. 2040/3030/4040 within ~10%. |
| D-05 | `schema/profiles.py:213` | `al_flat_bar_25x5` J = w·t³/3 = 1041.7 mm⁴ | Roark (as `_solid_rect` in the same file) = **910.4 mm⁴** | **DATASHEET-VERIFIED** | 14% high. |
| D-06 | `thermal/filaments.py:91,111,131` | PETG, ABS, ASA latent heat 32–38 kJ/kg | Amorphous polymers: **≈ 0** (no sharp DSC melting peak) | **DATASHEET-VERIFIED** | ~10% of enthalpy; only affects the heater-power limit, which rarely binds. |
| D-07 | `schema/printer.py:498` | E3D V6 structural stiffness 45 N/mm | ~300 N/mm from heatbreak-neck beam theory | FROM-MEMORY (Low) | Pinned at the bottom of the hotend stiffness ladder by `tests/test_z_axis_and_toolhead_stiffness.py:45-119,581-582`. |
| D-08 | `schema/materials.py` (ACM/Dibond) | **Fixed 2026-11-30:** E = 22 GPa → `SandwichPanelSection` (0.3 mm 70 GPa skins, LDPE core) evaluated at the sheet thickness; 3 mm homogenised E **14 GPa** (membrane), G 5.26 GPa, ρ 1270 kg/m³, yield 110 MPa, k 0.375 W/mK, ζ 0.00285 | 3A Composites DIBOND Technical Data Sheet (printed p. 7): E·I 34.5 / 86.5 / 162 / 384 N·m²/m at 2 / 3 / 4 / 6 mm (plate rigidity D, ν ≈ 1/3), so the 3 mm bending-equivalent modulus is **38.4 GPa** (not ~55); weight 2.9 / 3.8 / 4.7 / 6.6 kg/m², R 0.0047-0.0180 m²K/W, skin Rp0.2 110-175 MPa | **DATASHEET-VERIFIED** | Section reproduces E·I within 0.3 %, weight and R within 1 % (`tests/test_acm_sandwich_section.py`); separate membrane and bending stiffness at every thickness. PrintDB `materials/acm-dibond-panel` holds the same 3 mm values. |
| D-09 | `schema/profiles.py` T-slot J | J/(Iy+Iz) = 0.06–0.08 | No authoritative figure recalled | Unverified | Fixed by a prior audit and pinned by `test_t1`. Plausible, unverified. |
| D-10 | `schema/materials.py` `e3_ratio` (printed polymers), `fea/print_structure.py` infill law | **Fixed 2026-11-29:** ABS 0.75 → **0.91**, PET-CF 0.34 → **0.55**, PPA-CF 0.33 → **0.36**, PPS-CF 0.35 kept; infill $\bar\rho^{2}$ → **$0.8\,\bar\rho^{1.7}$** | ISO 527 Z / X-Y moduli: Bambu ABS 1960/2200, PolyLite ABS 2080.9/2246.6, Bambu PET-CF 2160/4730, Fiberon PET-CF17 3558/5481, Bambu PPA-CF 4300/11800, Bambu PPS-CF 2850/8230 MPa; bare gyroid compression: Bean et al. 2022 Table 1 (n = 1.69, C = 0.79 within-test), Bisin et al. 2019 Table 8 (C = 1.00, n = 1.72) | **DATASHEET-VERIFIED** | Ratios now hydrate from PrintDB `z_modulus_ratio`; built-in fallbacks match. PA12-CF (0.32) unchanged: its 6.2 GPa X-Y modulus matches no datasheet (Fiberon PA12-CF10 3311, Bambu PA-CF 4080 MPa), so a datasheet ratio would overstate E_Z. Baked superelements keep the old values until re-baked. Pinned by `tests/test_explicit_joints.py`, `tests/test_printdb_integration.py`. |
| D-11 | `schema/materials.py` `pa12_cf_printed` (E, `e3_ratio`), `thermal/filaments.py` `pa12_cf` | **Fixed 2026-11-29:** E 6.2 → **3.31 GPa**, E3/E1 0.32 → **0.55** | Fiberon PA12-CF10 TDS V1.1, dry, ISO 527: X-Y 3311.2 ± 134.9, Z 1806.6 ± 145.7 MPa (one specimen series). Cross-checks: Bambu PAHT-CF V3.0 3860 / 2180 MPa, Filalab PA12 CF15 3650 MPa as printed | **DATASHEET-VERIFIED** (10 % CF grade standing in for PA12-CF15) | No PA12-CF15 sheet gives printed X-Y and Z moduli (Fiberlogy 7300 and Spectrum 8000 MPa state no specimen type), so both values come from the one PA12-CF sheet that publishes the pair; the old 6.2 GPa matched no datasheet. `xol_compact` and `dragon_burner` re-baked; `write_explicit_bundle` now records the bake's reference modulus. Density 1.18 g/cm³ still matches no PA12-CF sheet (1.05–1.07). The FLSUN V400 example moves from −19.6 % to −20.5 % in X and misses the ±20 % band of its two touchstone tests; the band is not widened and the tests record the miss as an expected failure (`tests/test_hardware_fidelity_and_kb.py` `_flsun_x_in_band_or_recorded_miss`: fails again if the error returns inside the band or grows past 22 %). After B-23 (2026-11-29) it reads −19.97 %, 0.03 pp inside the band; the handling now waits until it is inside by more than 0.2 pp before asking to be removed. Pinned by `tests/test_printdb_integration.py`, `tests/test_explicit_joints.py`. |

Also uncited: RCSA joint constants `k_t1 = 150` and `k_t2 = 170` N·m/rad per 2.1 GPa
(`fea/rcsa.py:398-401`), `I_mount = 4.5e-9`, `A_mount = 1.8e-4` (`:291-292`). On
voron_trident_300 the hard-coded J1 rotation contributes 30.2 of 57.0 µm/N while the user's
`internal_stiffness_n_per_mm = 350` contributes 6.2 µm/N; result is
`hotend_bending_stiffness` 17.5 N/mm, and the stock ABS Voron trips `whip_risk`
(ratio 1.393 > 1.35). The maths is right; the calibration needs a cited source.

---

## 7. Group E — minor inconsistencies and naming

- `thermal/hotend.py:416` lumps block loss at 0.032 W/K; the FVM at `:190-193` sums to 0.05 W/K
  (5 × 0.004 + 10 × 0.003).
- `thermal/hotend.py:443` `bed_target` is computed and never used; the loop always runs to 100 °C.
- `heatup_time_215c_s` reports time to `t_target` (255 °C for ABS), not 215 °C.
- `thermal/hotend.py:514` `max_linear_speed_02x04` divides by 0.20 × 0.42.
- `kinematics/collision.py:45-46`: comment says about 75 + 80 mm, code uses `85 + ez/2`.
- `kinematics/solvers.py:552-555`: `shaft_bending_risk` is an OR of two conditions, so the
  evaluator prints "risk at 36 N belt pretension (> 45 N)" for delta_racer.
- `available_torque_at_vmax_nm` is evaluated at 70% of max rpm.
- `fea/klipper_shaper.py:739` `rec_accel = 0.9 * f²` for NONE is an undocumented constant
  (equivalent to allowing `a/ω²` ≈ 23 µm); write it as `delta_allow * (2πf)²` with a named
  tolerance.
- `gcode/simulator.py:339` hard-codes PLA 1.24 g/cm³ for filament mass.
- `fea/sensitivity.py:145-169` "Dailey" guard projects the repeated-mode subspace onto the
  excitation vector — sensible, but not Dailey's sub-eigenproblem. Rename or implement properly.
- Bed mount inset is 0.375 in the FE and 0.38 in `components.py`.
- `kinematics/solvers.py:556`: `frame_belt_preload_n` counts `2 * T0` (one belt loop) instead of
  `4 * T0` for two CoreXY belts.
- `gcode/simulator.py:292`: `virtual_print` checks `step_skip` against `1.15 * max_motor_accel` but
  never flags belt slip against `belt_max_accel_mm_s2`.
- `geometry/bom.py:350,1154-1228`: three different linear masses for 6 mm GT2 belt (`12`, `10`,
  `17 g/m`), and `belted_quad_z` with an explicit leadscrew prints the leadscrew short name inside a
  belt spec string.
- Fixed 2026-11-30: `fea/modal_damping.py` `_joint_loss_increments` added the whole
  `gantry_bracket.damping_delta` override to the bracket loss factor, but the override inspector
  reports the bracket material's catalog delta (+0.004 printed, −0.003 CNC, −0.0015 SLM) as its
  baseline and that delta is never applied (the body material's loss factor carries it). Pinning
  the override at its baseline added 2 × 0.004 of loss factor to a printed bracket. It now adds
  2 × (override − catalog delta); `tests/test_model_overrides.py` pins both the increment and the
  modal damping ratio. No benchmark machine sets this override.

---

## 8. Improvements (not bugs)

**Structural / modal**
- Put drive stiffness into the eigenproblem instead of combining frequencies afterwards (B-01).
- Evaluate over a small pose sweep. Scores come from the build-volume centre only; on the example
  recommended accel is 10 500 at `z_rel` 0.05, 7 400 at centre and 5 400 at `z_rel` 0.95
  (f1 44.7 / 41.6 / 37.3 Hz).
- Timoshenko shear deformation in the beam element. What-if with κ = 0.40 (extrusion) / 0.45
  (tube) / 5/6 (solid): raw modes drop 1–4.6%; structural Y drops 4.5–6% on doomcube, monolith,
  vzbot. `φ = 12EI/(κGAL²)`; keep Euler–Bernoulli as the `φ → 0` limit so benchmarks still pass.
- Member orientation: `beam_rotation_matrix` has no roll vector; the 0.99 threshold swaps Iy/Iz
  at 8.1° from vertical. Fine for square sections, limiting for 2040/3060.
- Smooth the accel recommendation. Secondary-mode filters (3 Hz exclusion, participation > 0.15,
  1% weight cut, 10–215 Hz window) create jumps: a 1.4% structural change moved doomcube X accel
  76 600 → 60 500, and delta_racer accel rose 28 600 → 35 300 when its frequency fell 1.5%. This
  hurts optimizer use.
  **Partly done (2026-11-28):** three of the four limits are now ramps. `fea/klipper_shaper.py`
  `secondary_mode_amplitude` gates each mode on sensor band (fades in 8–10 Hz, out 215–220 Hz),
  participation (fades in 0.10–0.15) and separation from the primary peak; `fea/modal.py`
  `_receptance_structural_freq_and_psd` scales each mode by how well it resolves from the
  dominant mode. Separation uses `resolved_peak_fraction`: merged inside 3 Hz, full at the
  reference peak's half-power bandwidth `2ζf`. The 3 Hz exclusion around the weighted structural
  frequency is gone, since that value is an average and not a resonance (B-02). First found on
  `voron_monolith_awd.yaml`, whose X twin modes (180.5 / 183.5 Hz) crossed 2.99 → 3.00 Hz when
  the Y carriages lost 5 g, flipping X from ZV 45 800 to MZV 37 600 at an unchanged 108 Hz.
  Against the 42 measured machines: matched-type frequency MAPE 8.69% → 8.65%, recommended
  shaper type equal to the measured one on 38 → 40 of 75 axes (FLSUN V400 X and Y, now MZV).
  **On the 2 Hz PSD grid this did not reduce the jump count** (±15% moving-mass sweep in 1% steps
  over the 22 examples: 15 → 14 acceleration jumps), because most of what remained was
  elsewhere: (i) the ZV/MZV choice itself sits on a tie for several machines and flipped back and
  forth while the mode list changed by under 1% (`corexy_fixed_gantry_300` X: MZV 9 900 →
  ZV 11 800 → MZV 9 300 → ZV 11 300 over 6% of mass). **Fixed (2026-11-28):** this was the 2 Hz
  PSD grid. The primary peak is a few bins wide, so it sampled differently as it moved between
  bins and rippled the ZV/MZV score ratio by about 3% around Klipper's 1.2 switching ratio.
  `NUM_FREQ_BINS` is now 216 (1.0 Hz): on the five jumpiest examples a ±15% moving-mass sweep in
  0.5% steps went from 26 type flips and 16 acceleration jumps to 6 and 6, the same as at 0.5 Hz,
  so what is left are single real crossings. Evaluation is about 8% slower. With the grid fixed
  the ramps above also show up: over all 22 examples (±15% moving mass, 1% steps) type flips
  went 20 → 6 and acceleration jumps 15 → 9 (grid alone: 8 and 11), and the doomcube case
  from this item is gone (2 flips, worst step 23% → none, worst 1.3%);
  (ii) which mode counts as dominant can switch (`ldo_voron_trident_revd_300` Y); (iii) the 1%
  weight cut, left hard on purpose: on machines whose top weight is a low-frequency mount mode
  (VzBot 330, 21 Hz) it sits on high-residue modes near 200 Hz, and a fade made the sweep worse
  (3 jumps, worst 27% with the cut; 5 jumps, worst 45% with a 0.75–1.25% fade). That cut needs a
  different significance measure, not a ramp. Also stepwise: the belt slack-branch duty
  threshold and rounding to 100 mm/s².
- Track gravity-sag peak-to-valley over XY (16 µm on the example) and gantry tilt rather than the
  absolute value.
- Z-belt stiffness is a constant 0.18 N/µm per corner (`builder.py:3314-3315`) while leadscrews
  use EA/L; make it span-dependent.
- Static inertial loads go through locked sliders into the X-beam and Y-rails; in a real CoreXY
  they react through the belts at the motor and idler corners.
- Corner-joint knockdown (`builder.py:1271-1273`) applies to columns only and is skipped with
  bolted panels. Panel membrane stiffness is scaled by the shear-buckling factor for all membrane
  action (`builder.py:2217`). Bed mount rotation uses a scalar geometric mean of roll and pitch
  (`builder.py:1823`), which loses 3-point anisotropy.
- Bed workpiece point: `_bed_wp_disp` ignores bed rotation unless feet exist. Negligible at bed
  centre; matters off-centre.

**Continuum**
- Incompatible-mode / EAS Hex8 (B-10) and QM6 membrane (B-19).
- RBE3 vs RBE2 default: on the default gusset, port stiffness differs 1.6× in `k_x` and 6.3× in
  `k_z`. A face bolted flat to an extrusion is closer to RBE2 in the normal direction; report
  both as bounds or weight RBE3 by bolt locations.
- Apply bed gradient bow in the FE as thermal moments `M_T = D(1+ν)·α·ΔT/t` so mount restraint is
  captured (`bed_plate_fem.py:301-334`).
- FDM strength: z-layer strength is a hard-coded 0.55 × yield for every material
  (`solid_fem.py:451`, `tet_fem.py:391`), only σ_zz tension is checked, and print direction is
  assumed to be grid Z.
- `hz_per_100g` for members assumes stiffness scales linearly with added mass
  (`sensitivity.py:759-760`, `:779`); for section growth I scales faster than A.

**Kinematics / mechatronics**
- Position-dependent belt stiffness (`k = EA/L` with real span lengths) for a workspace-dependent
  drive resonance.
- Integrate a torque–speed curve over the accel ramp instead of one 70%-speed point; add
  pulley/idler inertia and belt mass.
- Friction is a constant 2.5 / 3.6 N; rail preload and seal drag from `fea/components` could feed
  it. Ballbar friction uses the X-rail value on both axes.
- FOC model: the current loop is a lag state inside the closed servo loop since B-29; voltage
  saturation is still missing, so `servo_vel_bw_hz` is capped only by the 0.45x current-loop rule.
- The notch filter was cascaded on the position command; a TMC4671 biquad sits inside the
  velocity/torque loop where its 36.8° lag costs phase margin. The cascade was removed 2026-11-30
  (B-24) and the notch put on the torque command inside the closed loop (B-29).

**Thermal / extrusion**
- Cross or Carreau–Yasuda viscosity with a WLF/Arrhenius shift. A pure power law has no Newtonian
  plateau; in the 2 mm chamber at 15 mm³/s it gives about 2 600 Pa·s for PLA, inflating the
  chamber term (about 25% of ΔP).
- Graetz-number-dependent Nu instead of constant Nu = 3.66 × `C_core = 3.1`; the limit is
  currently independent of bore and filament diameter.
- Bed heat-up uses one-sided h = 14 W/m²·K with no radiation or underside loss.

**G-code / shaper / ballbar**
- Lookahead: add Klipper's `minimum_cruise_ratio` / `max_accel_to_decel` pass; scale Z moves by
  `z_ratio`; use each move's own accel in the centripetal limit.
- Volumetric flow uses the segment average; peak flow at `v_peak` triggers under-extrusion on
  short accelerating moves.
- Ballbar `G_xy` is measured about the nominal centre; ISO 230-4 uses a least-squares or
  minimum-zone centre. Add squareness, scale-mismatch and microstep-periodic terms.
- `ringing_reduction_pct` compares different time windows, which flatters long shapers.
- Welch with Hann at 1 Hz biases the half-power damping estimate about 8% high for a 48 Hz,
  ζ = 0.05 peak; a 3-parameter SDOF `|H|²` fit removes the window bias.
- Benchmark G-code uses a rectangular bead area (`w·h`); slicers use
  `(w − h)·h + π·h²/4`, about 13% less at 0.42 × 0.25.

---

## 9. Verified correct (coverage)

Do not re-audit these unless the code has changed.

**Beam FEA / modal** — `beam3d.py`: all Euler–Bernoulli stiffness terms in both planes incl. the
θ_y sign convention; consistent mass (156/420, 22L, 54, 13L, 4L², 3L²); axial 1/3–1/6; torsional
inertia uses polar `Ip = Iy + Iz` while stiffness uses torsion constant J; rotation matrix
right-handed in every orientation. K symmetric, exactly 6 rigid-body zero modes for 5
orientations, rigid-translation mass = ρAL, M positive definite. 16-element cantilever in three
orientations: tip deflection and twist exact to 1e-12; bending f1/f2 within 0.0005%; torsion and
axial within 0.04%. `solver.py`: unit conversions, CoG moment signs, belt preload
self-equilibrated, rigid-body least-squares fit for bed deflection. `modal.py`: generalized
problem and shift-invert usage, mass normalisation, 2π factors, modal compliance residue, feet
strain-energy share, Fox–Kapoor constants (8π²f), PSD scaling, damping bookkeeping.
`components.py`: Hertz constant, 2-row Gothic-arch factor, roll/pitch/yaw integrals, Ernst
catenary EA, Harris bearing deflection and Stribeck 5F/Z, 48EI/L³ and 3EI/L³ shaft cases,
Timoshenko bimetal curvature, gradient bow L²αq/(8k), elastica amplitude.

**Continuum** — `solid_fem`: isotropic D, transversely isotropic compliance, Hex8 B matrix,
Jacobian, 2×2×2 weights (patch test to 7 digits), consistent mass. `tet_fem`: Voigt strains,
quadrature, consistent traction, unit conversions. `shell_mitc4`: plate D, 5/6 shear factor,
MITC tying rows, HRZ mass; 6 rigid-body modes on a distorted tilted element; membrane patch test
to 1e-15; simply supported plate w/Navier = 0.996 (8×8), 1.0007 (16×16), 0.998 at a/t = 1000 (no
shear locking); f1/exact 0.991–0.998. `bed_plate_fem`: mount/carrier stiffness conversions,
series combination, in-plane spring construction incl. `kelvin_cone_vee_flat`, thermal bow sign.
`topology`: modified SIMP, analytic/FD sensitivity ratio 1.000000, Sigmund filter, OC update and
bisection (volume fraction exact). `superelement`: Guyan K (5.5e-16), Craig–Bampton full basis
reproduces all eigenvalues (1.5e-15), rigid-translation mass. `rcsa`: Timoshenko state matrix,
LM-FBS with joint flexibility, free-free rigid-body limits, clamped-free first frequency
176.28 Hz vs 176.53 Hz. `sensitivity`: Fox–Kapoor and adjoint sum rules hold on all 10 examples.

**Shaper / mechatronics / G-code** — ZV, MZV, EI, 2HUMP_EI, 3HUMP_EI amplitudes and times
bit-identical to the Klipper formulas (reference reproduced FROM-MEMORY); ZVDD; `estimate_shaper`,
`get_shaper_smoothing`, `find_shaper_max_accel` match the reference to rounding. SMOOTH_FLATNESS
polynomial re-derived (kernel sums to 1, V(f_n) = 0). Biquad notch depth, Q and peak-lag.
Half-power damping estimator within 1% for ζ 0.02–0.2. Trapezoid distance integrates to 7e-15
over 2000 random cases. Junction speed matches `a·jd·sin(θ/2)/(1 − sin(θ/2))` at six angles (90°
gives exactly SCV); centripetal limit matches. Stepper `k_θ = p·T_hold`, `k_lin = k_θ/r²`,
reflected mass J/r². CoreXY `T_cart`, `K_cart`, reflected inertia 2× / 4×, DC gain = I. ZOH
discretisation, circle kinematics.

**Kinematics / thermal** — FK/IK round trips, 5000 random points each: CoreXY 6e-14 mm,
Cartesian 0, delta 1.7e-13 mm. Pitch radius, rpm conversions, `pole_pairs = steps/4`, copper loss
2I²R. Belt tight/slack split `T0 ± F/2`, pluck frequency `(1/2L)·sqrt(T/μ)`, GT2 linear mass.
Pressure drop: Newtonian limit equals Hagen–Poiseuille to machine precision (254 647.9 Pa both);
power-law pipe and cone formulas match numerical integration. Thermal: `R_hb = L/(kA)`
(1013.5 K/W), lumped cold-side temperature agrees with a node balance to 0.03 °C, heater energy
balance and Graetz expression reproduce by hand. Section formulas for square tube (Bredt), round
rod, solid rectangle (Roark). Metals in `materials.py` (6063-T5, 6061-T6, 7075, MIC-6, 4140, 304,
Ti-6Al-4V, C360, C110) within datasheet scatter.

**Engine / builder** — all unit conversions at evaluator/builder interfaces. Gravity
`g = 9.80665`, −Z, applied to all mass (gravity load / g equals the mass-matrix total,
13.797 kg). Rail and filling mass folded into member density without double counting. Composite
rail section parallel-axis formula (hand 2.15e-8 m⁴ vs 2.166e-8). Shear-panel equivalent diagonal
area, ACM sandwich rigidity, cantilever stem, leadscrew series stiffness, bed-mount second
moments. Damping ratios 0.037–0.046 across examples. Score arithmetic reproduces
31.9 / 72.8 / 80.0 / 66.5 / 78.7 / 62.7; composite weights sum to 1.00. Pareto domination,
feasibility-first sorting, crowding distance, zero-range guard, knee selection.

**Smoke run plausibility** (`examples/corexy_voron_style.yaml`): f1 41.6 Hz; shaper X/Y 50.4 Hz
MZV / 43.7 Hz ZV; recommended accel 7 400 mm/s²; moving mass 0.411 / 0.451 / 1.056 kg; nozzle
stiffness 132 / 68 / 156 N/mm; hotend flow 23.8 mm³/s; heat-up to 215 °C in 38 s; cold side
35.8 °C; panel drum mode 19.2 Hz (hand formula ~21 Hz); bed first mode 138 Hz. All plausible for
a Voron-2.4-class machine.

---

## 10. Tests that pin current behaviour

Changing these findings means changing the test on purpose, with a reason in the commit.

| Test | Pins | Related finding |
|---|---|---|
| `tests/test_audit_fixes_thermal_kinematics.py::test_m1_corexy_diagonal_45deg_torque_and_rotor_inertia` | Current `t_req_y` CoreXY diagonal-share expression | B-06 |
| `tests/test_industrial_belts.py:34-38` | GT2 EA values (`50–150 kN`) | D-01 |
| `tests/test_motor_stiffness_and_nozzle.py:63-98,129,171,368` | Motor stiffness, 2× AWD ratio, 3.2× drive stiffness ratio, `1/f_eff²` bottleneck | B-01, B-04, D-01 |
| `tests/test_kalico_foc_beta.py:42-43,362-452` | 5-shaper tuple (no ZVD), Kalico velocity bands and `0.85/0.72` / `0.95/0.72` / `1.169` torque ratios | B-04, B-05, B-17 |
| `tests/test_klipper_shaper.py:96,176` | 5-shaper `SHAPER_NAMES` tuple (excludes ZVD / `SMOOTH_FLATNESS`) | B-17 |
| `tests/test_phase2_mechatronics_ballbar.py` | `M_SE < 0` scaling with v² | B-15, A-14 |
| `tests/test_bed_plate_fem.py:126,154-155,431-461` | Flatness/sag hierarchies incl. tilt and settlement; taco buckling parity | C-03, B-13 |
| `tests/test_bed_mounting.py:74-82,347-349,506-565,633-651` | Exact `k_restraint_thermal` values (`0, 8, 18, 22, 8000`), `< 25 µm` taco bounds, feet-rocking accel bands (`0.70–1.05×` bolted) | B-13, B-14 |
| `tests/test_audit_fixes_thermal_kinematics.py::test_t1_open_tslot_extrusion_torsional_constants` | T-slot torsion constants | D-09 |
| `tests/test_audit_fixes_thermal_kinematics.py::test_t3_rabinowitsch_power_law_and_arrhenius_pressure_flow` | Viscosity shift monotonic only (passes with A-06 fix) | A-06 |
| `tests/test_calibration_touchstones.py:33-44,107-113` | MGN9/12/15 rail masses (`0.320, 0.650, 0.920 kg/m` within 0.5%); bedslinger `y_moving = bed + carriage` | D-03, B-22 |
| `tests/test_z_axis_and_toolhead_stiffness.py:45-119,581-582,1123-1125` | `e3d_v6_groove` 45 N/mm bottom of stiffness ladder (`> 70%` share, `3×`/`10×` vs Chube); `+0.04 kg` belt mass on X | D-07, B-22 |
| `tests/test_bed_structural_loop.py:158-163`, `tests/test_audit_fixes_core_fea.py:402` | `combined_max_deflection_um == norm(u_noz - u_bed)` incl. gravity/belt | C-01 |
| `tests/test_pareto.py:69,78-79,87-103`, `tests/test_optimizer_pareto_mcp.py:59-62,108-143`, `tests/test_mcp_agent_tools.py:209-256` | Pareto `< 8.0 s` runtime, `max_accel > 2×`, `min_defl < 0.5×`, `_N_VARS == 12`, `internal_stiffness == 1850`, `nozzle_deflection_um` contract | A-10, C-01, C-06, C-07 |
| `tests/test_calibration_touchstones.py`, `tests/test_community_realism.py` | Headline frequencies and accels vs field data | every Group B item |

Coverage gap worth closing: `test_fea`, `test_audit_fixes_core_fea` and
`test_modal_limiting_causes` (31 tests) cover none of A-01, A-02, A-07, B-01, B-02, B-11.

---

## 11. Suggested order of work

1. **Group A, physics-facing first:** A-01, A-02, A-03, A-04, A-05, A-06, A-07. Each is a few
   lines plus one test. They do not interact.
2. **Group A, tooling:** A-08, A-09, A-10, A-12, then A-13 + A-14 together (both touch the FOC
   path), then the Low items.
3. **Scoring (Group C):** C-01 and C-02 first — they change what the optimizer chases, so they
   should land before any recalibration. Then C-03, C-04, C-05.
4. **Group B as one recalibration project, in this order:** B-11 (inertia) → B-01 + B-02 (coupled
   drive, receptance-based frequency) → D-01 (belt EA, re-fit) → B-03…B-06 (motor model) → B-07
   (filament data). Re-run the touchstone tests after each step and record the deltas.
5. **Solid FEA:** B-08 + B-10 together, then B-09.
6. **Datasheet pass (Group D)** with real lookups.

Commit prefixes per `AGENTS.md`: `fix:` for Group A, `phys:` for Group B, `test:` for added
coverage. Keep commits small and one finding each where possible.

---

## 12. Reproduction snippets

Run from the repo root.

**C-02 and C-01 — derating raises the score; deflection is mostly gravity**
```python
# uv run python this_file.py
import yaml
from printsim.schema import PrinterSpec
from printsim.engine import evaluate_printer

spec = PrinterSpec(**yaml.safe_load(open("examples/corexy_voron_style.yaml")))

def run(**kw):
    s = spec.model_copy(deep=True)
    for k, v in kw.items():
        setattr(s.kinematics, k, v)
    r = evaluate_printer(s)
    sf = r.static_fea
    comp = getattr(r, "composite_score", None) or getattr(r.scores, "composite", None)
    print(kw, round(sf.combined_max_deflection_um, 1),
          round(sf.accel_deflection_x_um, 1), round(sf.accel_deflection_y_um, 1), comp)

run()                        # 74.8, 12.8, 22.9, composite 62.7
run(max_accel_mm_s2=4000)    # 69.4,  6.4, 11.4, composite 66.7
run(max_velocity_mm_s=300)   # 74.8, 12.8, 22.9, composite 66.6
```

**A-02 — delta X/Y anisotropy; A-07 — non-determinism**
```python
import yaml, hashlib, json
from printsim.schema import PrinterSpec
from printsim.engine import evaluate_printer

def load(n):
    return PrinterSpec(**yaml.safe_load(open(f"examples/{n}.yaml")))

sf = evaluate_printer(load("delta_racer")).static_fea
print(sf.accel_deflection_x_um, sf.accel_deflection_y_um)   # 4.19 vs 2.86

for _ in range(3):
    m = evaluate_printer(load("corexy_voron_style")).modal_fea
    d = m.to_dict() if hasattr(m, "to_dict") else m.model_dump()
    print(hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10])
# three different hashes
```

**A-03 — false delta workspace warning**
```bash
uv run printsim evaluate examples/delta_racer.yaml | grep -i workspace
```

**A-05 — chamber temperature unused by the thermal model**
```bash
grep -rn "chamber_temp_c" src/printsim/thermal/
```

**B-08 — bracket stiffness staircase**
```python
from printsim.fea.bracket_designer import design_and_evaluate_bracket

for w in [4.9, 5.0, 6.0, 6.9, 7.0]:
    r = design_and_evaluate_bracket(
        "corner_gusset", wall_thickness_mm=w, material_id="aluminum_6061_t6",
        engine="hex8", rib_thickness_mm=0.0, bolt_hole_mm=0.0, fillet_mm=0.0,
    )
    print(w, round(r["stiffness_n_per_mm"]), round(r["volume_cm3"], 3),
          round(r["max_von_mises_mpa"], 2))
# 484, 1613, 1613, 1613, 3930 N/mm
```

The domain reviewers' fuller repro scripts were written to a temporary scratch directory and are
not part of the repo; the snippets above cover the findings that were independently reproduced.
For the rest, the quoted expressions and numbers in each finding are enough to rebuild a check.

# PrintSim code, mathematics and physics review

The [repair verification](#repair-verification) records the implemented changes and their results. The numbered findings document the original behavior at the reviewed revision.

Reviewed `main` at `fc586f60703bfe35da1deaf5cebec7d845c27e3f` on December 5, 2026. Seventeen findings below have a numerical reproduction or a failing application expression using real solver output. Findings 1–5 have high priority because they affect a strength assessment, operating limit, toolpath feasibility decision or replayed physical input. Findings 6–17 have medium priority. All source locations refer to the reviewed revision.

The review followed physical inputs from the printer schema through assembly, finite-element analysis, drive limits, thermal models, trajectory planning and results shown in Studio. Verification included the repository-wide test suite, both shaper regression gates, shipped-example physics checks, the Studio build, and independent load-case, virtual-work, energy-balance and path-geometry checks. The empirical comparisons use existing measurements. No new printer measurements were taken.

The examples below start from a fresh [Cartesian bedslinger](../examples/cartesian_bedslinger.yaml), [fixed-gantry CoreXY](../examples/corexy_fixed_gantry_300.yaml), or [Renocart](../examples/box_cartesian_renocart.yaml), loaded with `PrinterSpec.from_yaml`.

## High-priority findings

### 1. An unsupported solid receives a passing safety factor

Clamp the left piece of the following voxel mesh and apply 50 N to the separate right piece. No reaction at the clamp can balance that load. The solver reports **safe**, a **58.86** safety factor and **12.70 km** maximum displacement. Its diagonal stabilization supplies the entire missing load path. Studio displays the resulting failure mode as a pass. [Stabilization](../src/printsim/fea/solid_fem.py#L703) · [Strength verdict](../src/printsim/fea/solid_fem.py#L756) · [Studio verdict](../web/src/components/MetricsPanel.tsx#L904)

```python
import numpy as np
from printsim.fea.solid_fem import solve_solid_voxel_fea

occupied = np.ones((3, 2, 2), dtype=bool)
occupied[1] = False
result = solve_solid_voxel_fea(occupied, 5, force_n=(50, 0, 0))
print(result.failure_mode, result.safety_factor, result.max_displacement_um)
```

**Acceptance.** Detect unsupported loaded components or unconstrained loaded mechanisms before issuing any strength verdict. Check that a supported, connected control carries the applied force to its restraints. Artificial springs can aid diagnosis of an unstable model. [SOLIDWORKS guidance on soft-spring stabilization](https://help.solidworks.com/2021/english/solidworks/cworks/c_Use_Soft_Spring_to_Stabilize_Model.htm)

### 2. The reported maximum stress can miss a load case the solver already computed

The static solver evaluates eight acceleration directions. It picks the direction with the largest nozzle-to-bed displacement and recovers all beam and shell stresses from that single deformation. The stock bedslinger reports **0.6886 MPa** maximum stress and **210.57** minimum safety factor. Recovering stress in the same model for +X yields **0.7254 MPa** and **199.90** on `x_gantry_r`. On the fixed-gantry CoreXY, the reported **0.2533 MPa** for `col_fr_mid` reaches **0.4389 MPa** in the direction sweep. The bedslinger still passes this load case. Sign-off consumes the overstated minimum safety factor. [Load-case choice](../src/printsim/fea/solver.py#L940) · [Beam recovery](../src/printsim/fea/solver.py#L1023) · [Shell recovery](../src/printsim/fea/solver.py#L1049) · [Sign-off](../src/printsim/engine/signoff.py#L1659)

**Acceptance.** Envelope each member and shell over the requested load directions, record its governing case, and derive global stress and safety factor from those extrema. The displacement display can keep its own governing case. The reproduction used `element_internal_forces(..., include_gravity=True)` on each member's endpoints for each field `u_grav + u_belt + sx*u_x + sy*u_y`.

### 3. The thermal report presents flow above the hotend's temperature rating

The stock bedslinger specifies a **285 °C** hotend. Calling `simulate_hotend_thermal(spec, target_temp_c=320)` returns `reached` and **25.38 mm³/s** of usable flow. The ordinary evaluator also reproduces this with a **230 °C** rated hotend and ABS. It reports **255 °C**, `reached` and **17.35 mm³/s**. Heater power can establish a thermal equilibrium above the hardware rating. That operating point currently carries no over-rating indication. The existing thermal audit also identifies the missing rating check. [Setpoint resolution](../src/printsim/thermal/hotend.py#L841) · [Reachability](../src/printsim/thermal/hotend.py#L887) · [Thermal audit T13](physics/05_thermal_rheology_materials.md#L155)

**Acceptance.** Expose the installed temperature limit and an over-rating status to evaluation consumers. Preserve the physical heat-up estimate and prevent the above-rating operating point from being recommended as usable.

### 4. A slack Y belt disables independent X travel

Copy the bedslinger's primary belt into `gantry.y_belt` and set only its `pretension_n` to **1 N**. For `G1 X100 F600`, X's shaper ceiling remains **13,700 mm/s²**, yet its achievable acceleration falls from **13,700** to **0**. The virtual print marks the entire **100 mm X-only move** infeasible and names X as the failed axis. Kinematics first takes the minimum belt capacity over both drives. The evaluator then assigns that minimum to each belted axis. [Drive aggregation](../src/printsim/kinematics/solvers.py#L1634) · [Per-axis envelope](../src/printsim/engine/evaluator.py#L465)

**Acceptance.** Carry each installed belt's acceleration limit through the independent-axis envelope. Exercise X-only, Y-only and mixed moves with an asymmetric pair. The machine-wide minimum remains meaningful for motions requiring both axes.

### 5. A verified run replays with a different bed temperature

Evaluate the stock bedslinger with ABS and the YAML's omitted bed target. The heat-up model uses the filament default of **105 °C** and predicts **363 s**. The same report's structural-thermal calculation uses **60 °C**. Bundle the spec and G-code with `build_run_manifest` and call `replay_from_manifest`. Digest verification succeeds, but now even the heat-up model uses **60 °C** and predicts **146 s**. Serializing the schema default changes the meaning of field presence when the bundle is parsed. [Presence-based resolution](../src/printsim/thermal/hotend.py#L920) · [Manifest serialization](../src/printsim/engine/manifest.py#L117) · [Evaluator](../src/printsim/engine/evaluator.py#L1771) · [Bed plate model](../src/printsim/fea/bed_plate_fem.py#L419)

**Acceptance.** Resolve the effective bed setpoint once and preserve the difference between an automatic and an explicit setpoint through serialization. With ABS, check an omitted target and an explicitly requested 60 °C target. For each, direct evaluation, structural and thermal outputs, and verified replay should agree.

## Structural mechanics and assembly

### 6. The nozzle stiffness probe omits the reaction moment at the bed

On compliant supports, the solver measures nozzle displacement relative to the bed at the work point, including bed rotation. Its opposing unit force acts at the bed reference node with zero moment. For a measured displacement along unit vector **e**, with arm **r** from the bed node to the work point, virtual work requires a bed moment **−r × e**. On the bedslinger with `bench_surface="wood_desk"` and `toolhead_rel_pos=(0, 0, 0.95)`, reported Z stiffness is **294.45 N/mm**. Applying the work-conjugate load to the *same assembled stiffness matrix* gives **212.01 N/mm**. X changes from **58.38** to **51.30 N/mm**. [Work-point readout](../src/printsim/fea/solver.py#L551) · [Probe load](../src/printsim/fea/solver.py#L593)

**Acceptance.** Represent the scalar readout by a vector **L** and use that same vector to apply the unit load. Check the reported stiffness against **1/(Lᵀ K⁻¹ L)** in consistent units at the center and an off-center pose.

### 7. Benchtop foot springs resist a common rigid rotation

Set `frame.bench_surface="wood_desk"` on the fixed-gantry CoreXY and run `check_structure_invariants(spec, "desk")`. All four `feet_spring_*` elements fail the rigid-body check. Their nodes are **15 mm** apart but the spring offsets are zero. A common 1 mrad pitch produces **15 µm** of artificial spring shear. The normalized residual is **0.015** against a **0.000001** tolerance. This changes the modeled support stiffness. [Bench-node placement](../src/printsim/geometry/builder.py#L1736) · [Spring offset](../src/printsim/geometry/builder.py#L1761)

**Acceptance.** Use the physical lever arm with the spring element's sign convention or place its two ends at a common connection point. Test the six rigid-body motions for the two-body printer–bench connection.

### 8. The mass invariant compares the printer plus desk with the printer alone

The same desk case fails a second, independent check. Unit rigid translations mobilize **30.66438 kg** in X, Y and Z. The check expects the printer's shipping mass, **12.66438 kg**. The difference is precisely the modeled **18 kg** bench. [Invariant](../src/printsim/engine/invariants.py#L171) · [Bench mass convention](../src/printsim/geometry/builder.py#L3144)

**Acceptance.** Use the expected mass of all bodies included in the dynamic system for this check. Verify the printer-only shipping mass separately and retain detection of genuinely missing mass.

### 9. Clipped enclosure faces acquire stresses for standoffs they do not have

On the fixed-gantry CoreXY set `panel_spacer_mode="bolt_standoffs"`, `panel_mounting="clip_enclosure"`, and override only the rear to `bolted_structural`. Static FEA emits **24** standoff stress records on the clipped left, right and top faces, eight per face. The `cbush_left_0_0` entry even reports **4.05 µm** of slip. Recovery accepts every panel spring in a list of bays once any face uses standoffs. [Stress recovery](../src/printsim/fea/solver.py#L1096) · [Per-bay assembly](../src/printsim/geometry/_builder_panels.py#L591)

**Acceptance.** Select actual standoff connections during recovery. In this case only rear-face standoffs should contribute to the reported hardware stresses.

## Thermal models and Studio

### 10. Removing the lid through a face override leaves its thermal insulation in place

On the fixed-gantry CoreXY, set the top face's mounting override to `none`. The structural assembly removes all four top shell elements. The chamber retains the fitted-lid result of **4.521 W/K** enclosure conductance and **28.83 °C** equilibrium. Removing the same lid with `frame.top_panel=False` gives **11.215 W/K** and **25.08 °C**. The thermal face loop reads material and thickness while overlooking the mounting override. [Thermal face selection](../src/printsim/thermal/chamber.py#L263) · [Open-top conductance](../src/printsim/thermal/chamber.py#L276)

**Acceptance.** Derive installed area, open area and panel heat capacity from the resolved faces. Both ways of specifying the same open lid should give the same conductance, equilibrium and transient.

### 11. Heat delivered to the heatsink is missing from the heater's energy budget

At a 215 °C target and 25 °C ambient, the bedslinger model transfers **3.04 W** of parasitic heat into the sink. That transfer is absent from the block's **10.10 W** reported steady loss and its transient loss coefficient. With a schema-valid **12 W** heater, the report marks the target reachable and assigns **0.896 mm³/s** flow, although the modeled loss terms sum to **13.14 W** at that target. The 300 s transient times out. The existing thermal audit identified the missing term. [Sink input](../src/printsim/thermal/hotend.py#L859) · [Block loss](../src/printsim/thermal/hotend.py#L879) · [Thermal audit T12](physics/05_thermal_rheology_materials.md#L154)

**Acceptance.** Balance each inter-node heat transfer on both nodes. Use the resulting heat budget for equilibrium, transient losses and available melt power. Check a heater rated between the old and corrected losses.

### 12. An unreachable bed target breaks Studio's thermal results view

On the bedslinger's 235 × 235 mm bed, set the heater to **51 W** and the target to **160 °C**. Schema validation succeeds. The API representation correctly gives a **90.96 °C** equilibrium, `bed_heatup_status="unreachable"` and a null heat-up time. Evaluating the Studio formatting expression with that payload throws `TypeError: Cannot read properties of null (reading 'toFixed')`. The TypeScript type also declares the field as an unconditional number. [Studio expression](../web/src/components/MetricsPanel.tsx#L5460) · [Type declaration](../web/src/types.ts#L3728) · [API serialization](../src/printsim/thermal/hotend.py#L103)

**Acceptance.** Represent the nullable result in the frontend contract and render the bed's status for both unreachable and timeout cases. Test the actual metrics view with these payloads and a successful heat-up.

## Motion, metrology and validation

### 13. A belt choice alters ballbar results on a fully linear-drive machine

Set both Renocart drive kinds to `linear_motor`. Run `simulate_time_domain_metrology` with `shaper_name="NONE"`, changing only the unused belt type from `gt2_6mm` to `htd3m_15mm`. Reversal backlash changes from **8.55 to 13.80 µm**, circularity error from **17.09 to 22.97 µm**, and quadrant glitch from **9.97 to 14.62 µm**. The ballbar adds tooth and idler play from the primary belt to both Cartesian axes. [Backlash construction](../src/printsim/gcode/ballbar.py#L664)

**Acceptance.** Resolve installed play sources per axis. Unused belt settings must have no effect on a fully linear machine. On a hybrid machine, changing a real belt should affect its own axis.

### 14. The XY belt trajectory drops elapsed time for pure Z and extrusion moves

Pass `G1 Z30 F60\nG1 X10 F600` to `gcode_trajectory` with a **1.5 s** cap, **1 ms** sampling and zero settling time. The result reaches **X = 10 mm**, ends at **1.002 s** and says it completed the path. The Z move alone needs at least **30 s**. Replacing it with `M83\nG1 E-3 F60` also moves X inside the time window, although retraction alone needs at least **3 s**. [XY trajectory loop](../src/printsim/gcode/trajectory.py#L189)

**Acceptance.** Keep XY still while the non-XY command consumes its planned time. The capped trajectory in both examples should stop at X = 0 and report truncation.

### 15. Replay and sweep runs silently discard the minimum cruise ratio

For `M204 S1000\nG1 X10 F6000`, build bundled manifests with `minimum_cruise_ratio` equal to **0** and **0.5**. Their digests differ. Both replays give **0.200 s**. Starting and ending at rest, the half-cruise case requires **5 mm** at constant speed, a **70.71 mm/s** peak, and **0.2121 s** total. Replay and sweep forward the setting only when introspection finds it in the evaluator's signature. The parameter is absent. [Replay](../src/printsim/engine/manifest.py#L479) · [Sweep](../src/printsim/engine/sweep.py#L225) · [Evaluator signature](../src/printsim/engine/evaluator.py#L1730)

**Acceptance.** Carry the requested ratio into the virtual print planner. Verify the two different time profiles through the public replay and sweep entry points.

### 16. An exact path fails the software-in-the-loop corner-deviation budget

Use the reference polyline in mm `[(0, 0), (20, 0), (20, 0.1), (0, 0.1)]`. Give the simulated path exactly those three straight legs, sampling the outward leg at its endpoints and the return leg at 300 evenly spaced points. With a **25 µm** budget, `audit_corner_deviation` reports **100 µm** missed distance and fails the budget. The geometric distance is zero. Above 256 points the search considers only the four nearest segment midpoints. Nearby short segments can exclude the long segment containing the query point. [Candidate search](../src/printsim/sil/serval_bench.py#L187)

**Acceptance.** Use a segment search whose pruning bounds guarantee the closest segment is retained. Verify zero distance for the example with sparse and dense sampling in both directions.

### 17. The shaper regression gate compares different measurement cohorts

The baseline contains **50 entries / 91 axes** and the current run contains **65 / 118**. The gate compares their overall mean absolute percentage errors directly and reports an improvement from **8.39% to 6.83%**. Matching by machine ID, axis, measured frequency and named shaper leaves **84** comparable axes. Their error improves from **8.01% to 6.94%**. Both comparisons pass for this revision. Adding easy cases or removing difficult ones could conceal a future regression on recorded machines. [Regression decision](../src/printsim/cli.py#L2420) · [Baseline](../data/touchstones/shaper_baseline.json)

**Acceptance.** Gate changes on paired measurements, report additions and changed targets separately, and flag the loss of coverage. Include a fixture where adding low-error rows would otherwise hide regression on shared rows.

## Verification and interpretation

| Check | Result |
| --- | --- |
| `uv run pytest -n auto -q --tb=short` | 2,933 passed, 5 skipped and 3 expected failures in 549.25 s, with four identical FastAPI test-client deprecation warnings from separate workers. |
| `uv run printsim check --physics` | 2,956 passed, 0 failed, 2 waived and 2 skipped across 463 targets. No stale waivers. |
| `npm run build --prefix web` | Style check, all 52 frontend tests, TypeScript and production build passed. |
| All-architecture shaper gate, +0.3 percentage-point threshold | Passed. 6.83% mean absolute percentage error across 118 axes. 84 axes within 10%, 112 within 20%. |
| CoreXY shaper gate against its own baseline, same threshold | Passed. 6.37% mean absolute percentage error across 112 axes in 62 entries. |
| Controlled comparisons and damping | All 35 frequency shifts had the measured direction. Mean frequency-ratio error was 4.83%. Damping error was 28.05% on 50 axes, with −14.95% mean signed error. |

The all-architecture corpus has 60 tier-one measured entries, five community entries, and zero entries meeting the project's gold-standard criteria. Several rows describe different configurations of the same machine. These numbers support a more specific conclusion than a simulator-wide accuracy percentage. On the existing corpus, fitted shaper frequencies reproduce more closely than damping. Structural strength and thermal reachability have separate acceptance checks above. [Measurement manifest](../data/touchstones/shaper_benchmarks.yaml) · [Gold-standard criteria](GOLD_STANDARD_MACHINES.md)

The benchmark commands below reproduce the two regression checks. The review used the existing environment with `uv run --no-sync`, four pytest workers, and single-threaded BLAS.

```sh
uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3
uv run printsim shaper-benchmark --arch corexy --compare data/touchstones/shaper_baseline_corexy.json --max-regression-pp 0.3
```

## Repair verification

| Findings | Behavior after repair | Regression coverage |
| --- | --- | --- |
| 1 | A force on an unsupported voxel component raises a load-path error. The STL endpoint returns HTTP 400. A connected fixture must balance the applied force before the solver reports a safety factor. | [Voxel and support tests](../tests/test_fea.py) · [STL endpoint](../tests/test_solid_fem_and_mcp.py) |
| 2 | The stock bedslinger's governing beam is `x_gantry_r` at +X, **0.72537 MPa** and **199.90×**. Beams and shells record their governing acceleration directions independently of the displayed displacement. | [Beam and shell envelope tests](../tests/test_fea.py) |
| 3, 11 | A 285 °C hotend can thermally reach 320 °C in the simulation, but the rating excludes that setpoint from usable flow and pressure advance. At 215 °C, the corrected steady loss is **12.875 W**. A 12 W heater reports unreachable and zero flow. | [Hotend energy balance and rating](../tests/test_kinematics_thermal.py) |
| 4, 13 | With the 1 N Y belt, X retains **13,700 mm/s²** and completes the 100 mm move. Y stalls. In the fully linear Renocart, both unused belt choices give **0 µm** belt backlash and **8.2165 µm** circularity. | [Independent drives and virtual print](../tests/test_review_motion_2026_12_05.py) |
| 5, 15 | ABS evaluation and replay both select **105 °C** and **363 s** when the bed setpoint is automatic. An explicit 60 °C remains explicit. Version 1.0 manifests keep their recorded numeric bed temperature. On the 10 mm test move, a cruise ratio of 0 gives **0.2000 s** and 0.5 gives **0.2121 s**. | [Setpoints](../tests/test_bed_reachability.py) · [Manifest compatibility](../tests/test_run_manifest.py) · [Replay and sweep timing](../tests/test_review_motion_2026_12_05.py) |
| 6–9 | The corrected off-center Z probe gives **212.03 N/mm**, including the corrected bench joint. All four feet pass the rigid-motion check. The dynamic mass is **30.66438 kg**, including the 18 kg desk. Only the bolted rear face produces standoff stresses in the mixed enclosure. | [Structural, panel and mass checks](../tests/test_fea.py) |
| 10, 12 | Both ways to remove the lid yield **11.215 W/K** and **25.08 °C**. Studio renders a reached, timed-out or unreachable bed, and shows the hotend rating when exceeded. | [Chamber comparisons](../tests/test_chamber_cpap_thermal.py) · [Rendered Studio metrics](../web/scripts/spec-edits.test.mjs) |
| 14, 16 | The 1.5 s trace ends at X = 0 during the Z lift or retraction. Identical polylines with uneven sampling meet the 25 µm budget. Indexed distances also agree with exhaustive point-to-segment distances on an irregular path. | [Trajectory and geometric regressions](../tests/test_review_motion_2026_12_05.py) |
| 17 | The all-architecture gate compares **84 matched axes**, with frequency error **8.01% → 6.94%** against the tracked baseline. It reports **27 added**, **7 changed** and **0 removed**. CoreXY gives **6.61% → 6.29%** on **78 matched axes**. | [CLI gate](../tests/test_agent_workflow.py) · [Mixed-cohort regression](../tests/test_review_motion_2026_12_05.py) |

The paired percentages compare with the tracked historical snapshots. The current full corpus gives **6.83%** across **118 axes** both before and after the repairs. The CAD and physics gate passed **2,956** checks with two existing waivers and two skips. The Trident belt routing check reported zero errors and warnings across both loops, and all six X-ray panels were inspected. The Studio production build passed its style check, 55 frontend tests and TypeScript compilation.

The parallel Python suite passed **2,956** tests in 508.87 s, with five skips and three expected failures. A final targeted run passed all **62** tests covering motion, voxel and beam FEA, thermal behavior, manifest replay, shared assembly and WebAssembly dispatch. It included the randomized comparison with exhaustive point-to-segment distances added after the full suite started.

The live Studio session served the rebuilt bundle. Its active Siboor Trident AWD scene also reported existing differences between rendered and solver positions of **26.868 mm** at the nozzle tip and **11.577 mm** at the hotend mount, against a **0.5 mm** tolerance. The carriage attachment and hotend yaw agreed. This CAD placement issue is separate from the 17 findings above.

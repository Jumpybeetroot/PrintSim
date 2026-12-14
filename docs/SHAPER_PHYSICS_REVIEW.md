# X resonance and shaker damping review

13 December 2026 · [Benchmark measurements](../data/touchstones/shaper_benchmarks.yaml) · [Model equations](physics/02_modal_adjoint_shaper.md#13-carriage-losses-during-the-shaker-sweep)

## Where the X discrepancy enters

At revision `ff8fe6f`, the 19 gold configurations were stages of one Trident
testbed. Each of the 11 recorded X peaks was underpredicted. The error was
already present before selecting a shaper. Signed errors below use
$100(f_{predicted}/f_{measured}-1)$, averaged per observation.

| Evidence | X mean error | Y mean error |
| --- | ---: | ---: |
| Gold PSD peaks | −12.14% (11) | +0.79% (19) |
| Gold headline shaper frequencies | −12.36% (11) | +0.61% (19) |
| Gold uncapped individual shaper fits | −11.55% (53) | +0.63% (95) |
| Development headline frequencies excluding the 22 testbed stages | −0.82% (61) | −0.12% (65) |

The fits share the same spectra. Repeated observations improve comparisons
within the testbed, but provide limited evidence for a global correction.
The 368 g centered mass with a carriage accelerometer also showed this
discrepancy (89.06 Hz predicted peak, 101.6 Hz measured). That makes the
Beacon sensor position alone an unlikely explanation.

## Controlled numerical checks

These are simulated changes to `komikaze_testbed_tc3_printed_mono_14a`.
Use `build_benchmark_spec`, change one input at a time, then call
`solve_modal_fea(build_assembly(spec, panel_mesh_n=3), include_adxl_diagnostic=False, part_fields=False)`.
The table reports `shaper_x.effective_freq_hz` and `shaper_y.effective_freq_hz`.
The measured PSD peaks were 92.3 Hz and 59.9 Hz. A spectral bin can differ
slightly from the modeled effective frequency.

| Change from TC3 | X (Hz) | Y (Hz) |
| --- | ---: | ---: |
| None | 80.97 | 59.23 |
| Relocate the sensor to the X carriage | 81.08 | 59.35 |
| Remove 20 g of moving umbilical mass | 82.68 | 59.71 |
| Set `subsystem_isolation.rigid_frame` | 92.93 | 61.60 |
| Set `subsystem_isolation.rigid_gantry` | 94.19 | 64.63 |
| Set `subsystem_isolation.rigid_motors` | 89.73 | 66.00 |

Several idealized stiffness changes move X in the right direction and
overshoot Y. Those limits cannot uniquely identify the cause. Keep the
global stiffnesses unchanged. A useful discriminating experiment would
record synchronous carriage, frame and bed response under the same excitation,
then repeat with changed panel restraint. Relative motion separates frame
flex from drive motion. Reserve a second machine before any recalibration.

## Damping

The [shaker calculation](../src/printsim/fea/modal.py) now includes cable and
pulley dissipation when computing the friction contribution to stroke and width.
The derivation follows the existing PrintDB reference
`references/dynamics/friction-stribeck-lugre-stick-slip` §5. No coefficients
were fitted to the gold measurements.

On the original 90 scored axes, signed damping error moved from −8.43% to
−8.13%. Mean absolute percentage error moved from 22.36% to 22.37%. Gold
axes improved from 17.42% to 17.31%, while axes outside the testbed changed
from 25.41% to 25.52%. This correction improves the energy balance. The
results do not establish better absolute damping accuracy across printers.
Frequency MAPE remained 6.83% in the isolated pre-Hero-Kalico carriage comparison, with 50 of 50 change directions correct (`4.02%` baseline / `4.01%` live ratio MAPE).

Separately, one historical Kalico graph lists six smoothers alongside its three pulse shapers.
Using that recorded list instead of inferring the firmware from the run date changes the original
162-axis mean to 6.85% on the parent solver and 6.86% on the current solver. Across the
[expanded set](SHAPER_EVIDENCE.md), both round to 7.44%. The two new Voron 2.4s
overpredict X by 29.98% and 18.60%, respectively. Neither provides evidence for a uniform
increase in predicted X frequency. Their hardware assumptions limit transfer to the Trident.

For pre-change Klipper recommendations, the solver matches 29 of the original 44 labels
and 6 of 11 new retrospective labels. The reference matches 30 of 44 and 6 of 11.
Greg's printed Monolith X pick moved from EI to MZV as the estimated measured damping
changed from 0.0352 to 0.0354. The EI frequency stayed at 111.97 Hz. The tests keep the
original 64% floor on the 44 development labels and separately protect the six validation
matches so the cohorts cannot offset each other.

## Raw accelerometer calibration

There was also a mismatch between the raw log reader and damping correction.
The reader used a Hann window with 1 Hz bins on long recordings. The
correction assumed a Klipper Kaiser window and a 3200 Hz sensor. Both paths
now use the Klipper window and the log's sample rate. Short logs still yield
a spectrum, but the report leaves the underlying damping estimate empty if
there are too few samples for the nominal window. Already processed PSD
files have no sample timestamps and retain the original default rate.

The [time-domain test](../tests/test_shaker_dissipation.py) uses a 36 Hz
single-degree-of-freedom oscillator with known damping ratio 0.050, excited
from 16 to 56 Hz at 1 Hz/s. The table shows inferred damping after removing
window broadening.

| Sample rate | Prior estimate | Corrected estimate |
| ---: | ---: | ---: |
| 1200 Hz | 0.04268 | 0.05014 |
| 1800 Hz | 0.04268 | 0.04863 |
| 3200 Hz | 0.04269 | 0.05027 |

These are synthetic checks of the measurement pipeline. The hardware
benchmark uses previously reported readings and receives no credit for
this improvement. PrintDB source for the acquisition settings is
`references/dynamics/klipper-resonance-measurement-shaper-autotune` §2.

## Paired firmware replay

The low-drag square test exposed a second use of the equivalent Coulomb
loss. Both the feedforward table and the CoreXY plant already apply an
explicit rail force. The [firmware lab](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#paired-kalico-firmware-lab)
now requests the residual damping from the same modal calculation. Viscous
losses remain in both plans. Shaper predictions retain the full spectral width.

With drag at 70% of nominal on the reference square, the tracking controller
produced a 56.77 µm peak contour error. The friction-aware controller gave
56.34 µm. Before separating the losses, the corresponding errors were 56.862
and 56.870 µm. This comparison is a simulation on one trajectory.

## Verification on December 13

- Both [strict benchmark comparisons](GOLD_STANDARD_MACHINES.md#regression-coverage)
  passed. The full rerun after the firmware change produced identical predictions
  for all 97 configurations and 50 comparisons.
- `printsim check --physics` passed 3,187 checks with two existing waivers
  and two skips. `npm run build --prefix web` passed all 67 tests.
- `pytest -n auto -q --tb=short` initially reported 3,790 passes, six failures,
  five skips and three expected failures. The contour failure above was fixed.
  All 464 tests in `tests/test_firmware*.py`, `tests/test_shared_fe_system.py`
  and `tests/test_wasm_dispatch.py` passed together. Four real-time firmware
  tests passed on a separate rerun without competing workers.
- The local PrintDB check found 14 records in the sibling checkout's private
  directory. All nine tests in `tests/test_printdb_integration.py` passed with
  `PRINTDB_ROOT` pointing to an isolated copy of the community data and schemas.
  Keep private records local. For future blind validation, follow the
  [prediction freeze protocol](PHYSICAL_MEASUREMENT_CAMPAIGN.md#freeze-and-score-a-new-printer).

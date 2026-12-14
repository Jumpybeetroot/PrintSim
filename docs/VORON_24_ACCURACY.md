# Why the two Voron 2.4 predictions run high

On December 13, 2026 the [two owner reports](SHAPER_EVIDENCE.md#retrospective-validation)
gave a mean absolute frequency error of **28.06%** on four axes. All predictions
were high. On X, both spectra peak lower than the simulation. On Y, the
simulation also misses how the response splits between frequencies. These
results give two reasons to investigate the model before changing a stiffness
constant. Both printers were selected retrospectively.

## Which frequency is being compared?

The benchmark matches the owner's named filter on the same axis. Each owner
selected MZV for X and 2HUMP_EI for Y. PrintSim would have selected MZV for
both axes. The four links below open the owners' plots. Plot readings are
approximate. Scoring uses only the exact frequencies from the consoles.

| Scan | Main features on owner plot (Hz) | Simulated peaks over 10% of maximum (Hz) | Owner fit (Hz) | Same filter in PrintSim (Hz) | Error |
| --- | --- | --- | ---: | ---: | ---: |
| [250 X](https://github.com/quchen/voron/blob/907af146a3c6f4af029693718773a3269a2265e1/pictures/2022-11-19/4_input-shaping-x.png) | 49 | 62, 86 | 48.8 | 63.43 | +29.98% |
| [250 Y](https://github.com/quchen/voron/blob/907af146a3c6f4af029693718773a3269a2265e1/pictures/2022-11-19/5_input-shaping-y.png) | 35, weaker near 22 and 69 | 43, 60 | 48.6 | 66.13 | +36.07% |
| [300 X](https://github.com/bassco/klipper-configs/blob/f0f9ce93c06480ddfe6082f161c3bc6c8368121e/v24/shaper_calibration_x_20220611_200739.png) | 47 | 56, 78, 91 | 48.4 | 57.40 | +18.60% |
| [300 Y](https://github.com/bassco/klipper-configs/blob/f0f9ce93c06480ddfe6082f161c3bc6c8368121e/v24/shaper_calibration_y_20220611_200739.png) | Y near 32 and 38, Z near 57 | 39, 54 | 46.8 | 59.71 | +27.60% |

On the 300 mm Y scan, the tallest combined peak comes mainly from the plotted Z
channel. Sensor orientation and mounting matter. Assigning that peak to the
gantry from this plot alone would be speculative.

The same Y scans give MZV fits of 37.0 and 37.2 Hz. PrintSim gives 44.50 and
39.98 Hz (+20.28% and +7.47%). The ratio of 2HUMP_EI to MZV frequency is
1.31 and 1.26 in the console logs, versus 1.49 for both simulated spectra.
A uniform rescaling of all predicted frequencies would preserve this mismatch.
Removing all secondary modes from the synthetic spectra while retaining the
primary frequency, damping and firmware left the four headline fits unchanged
to 0.01 Hz. The modeled secondary response has little influence on those picks.

## One change at a time

Each run starts again with the [stock preset](../examples/corexy_voron_style.yaml)
and [owner-specific overrides](../data/touchstones/shaper_benchmarks.yaml).
The starting belt tension is 9 N, motor current 1.45 A and head mass 398 g.
The solver's X moving mass includes other hardware and totals 484 g. The
250 mm run uses nozzle center at Z 25 mm, while the 300 mm run assumes the
gantry center at half travel. Alternate Z swaps low and middle fractions
within the same coordinate reference.

| Changed input | 250 X / Y fits (Hz) | 300 X / Y fits (Hz) | Four-axis mean absolute error |
| --- | ---: | ---: | ---: |
| Baseline | 63.43 / 66.13 | 57.40 / 59.71 | 28.06% |
| Add 100 g to head | 57.83 / 62.43 | 52.30 / 56.52 | 18.94% |
| Add 100 g to gantry carriages | 63.43 / 63.18 | 57.40 / 57.25 | 25.23% |
| Double Z carriage blocks | 63.86 / 66.38 | 57.83 / 59.96 | 28.77% |
| Milled Z joints | 64.11 / 66.62 | 57.90 / 60.21 | 29.19% |
| Belt tension 6 N | 58.34 / 60.45 | 53.31 / 55.03 | 17.91% |
| Belt tension 12 N | 66.13 / 69.35 | 59.59 / 61.94 | 33.42% |
| Belt axial stiffness EA −20% | 59.23 / 61.94 | 53.81 / 55.78 | 19.79% |
| A/B tension mismatch 20% | 63.43 / 66.13 | 57.40 / 59.46 | 27.93% |
| XY current 0.9 A | 61.35 / 64.15 | 55.85 / 58.23 | 24.38% |
| Remove panels | 63.36 / 66.13 | 56.62 / 57.74 | 26.57% |
| Halve in-plane frame corner rotational stiffness | 63.27 / 66.13 | 56.57 / 59.23 | 27.30% |
| Alternate Z | 62.25 / 64.90 | 59.34 / 61.44 | 28.75% |

The size of each perturbation was chosen to expose sensitivity. The owners'
actual values remain uncertain. These probes provide no basis for setting
belts to 6 N or adding mass. Even those cases leave all four fits high.
Halving corner stiffness changed the first structural mode from 53.90 to
48.14 Hz and 39.58 to 35.79 Hz respectively, but moved the named fits
by less than 1 Hz. Frame frequency alone would give a misleading diagnosis.

**Next measurement.** Record belt span and pluck frequencies, operating
temperature, current and dressed head mass on one machine. Repeat a Y sweep
with the same sensor at the head and carriage. Keep separate X/Y/Z traces,
then repeat with a known mass change at the original position. This separates
the frequency shift under a changed load from the way the sensor sees each
mode. Use the [campaign protocol](PHYSICAL_MEASUREMENT_CAMPAIGN.md) to
reserve a fresh printer before calibrating any coefficients.

## Reproduce

```sh
uv run python scripts/voron_24_accuracy.py
uv run python scripts/voron_24_accuracy.py --json > /tmp/voron-24-study.json
uv run pytest -q tests/test_voron_24_accuracy.py
```

The [script](../scripts/voron_24_accuracy.py) runs 26 simulations. JSON includes
each change, all 20 baseline filter fits, the primary-only check and the
simulated drive and thermal checks. All four baseline frequencies, signed
errors and peak bins matched `printsim shaper-benchmark`. The linked plots
and fit data are recorded in PrintDB under
`references/dynamics/retrospective-shaper-measurements-six-printers`.

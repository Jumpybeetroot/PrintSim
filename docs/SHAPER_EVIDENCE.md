# Physical printers in the shaper benchmark

The [manifest](../data/touchstones/shaper_benchmarks.yaml) separates observation IDs from physical printers. In the December 2026 review, 97 observations covered 35 identified printer groups. Of those, 34 have absolute axis measurements. Yak's two panel configurations have only a measured ratio. The remaining 14 observations lack a traceable measurement on an individual machine.

The [measured upgrade replay](MEASURED_UPGRADES.md) scores within-printer changes. The [Voron 2.4 investigation](VORON_24_ACCURACY.md) compares the owners’ spectra, named filters and 26 controlled simulations.

## Identity rules

- Keep `id` unique to the configuration and `machine_id` stable across runs, repairs, firmware changes, sensor swaps, temperature changes and upgrades. Keep a rebuilt machine in its original group when a comparison reuses parts or observations. Avoid splitting related configurations between development and validation.
- Use `unknown:<row_id>` when the physical source of a measurement cannot be established. This covers the five historical community averages and nine configuration files without a documented calibration run. A saved setting may have been copied, edited or calibrated on different hardware.
- Treat a named group as a conservative unit of analysis. It can contain related builds whose exact hardware continuity is uncertain. It does not guarantee independence from other owners' hardware or methods.

## Grouping decisions

| Group | Observations kept together |
| --- | --- |
| `komikaze_trident_300` | The March rail swap and the 22 Trident testbed configurations, including all 19 gold rows. Both studies describe the same owner's 300 mm Trident. They share a group conservatively. The [Silverback V2.7611](monolith_discord_benchmarks.md#9-silverback-v27611-300-doomolith-awd--fabreekouls-lightweight-mgn12h-controlled-ab-swap) has a different frame and gantry. |
| `cloakedwayne_monolith_300` | [Road to 50k](monolith_discord_benchmarks.md) drive mode, current, belt and joint changes, including the uncertain early 9 mm observation. That observation adds no independent printer. |
| `greg_trident_300` | All nine stages and firmware variants of the Trident rebuild, including the frame change. |
| `jeffk_trident_300`, `stas_braslav_hm350`, `grim_reaper_formbot_v02` | Temperature and retensioning, belt tension and sensor placement, respectively. |
| `zruncho_monolith_zero`, `hvf_siboor`, `bsmt_v24_350`, `yak_monolith`, `tridentbert_trident_300` | The respective drive, beam, toolhead, panel and cooling comparisons. |

Of the 50 historical sweeps, 46 compare observations in the same identified group. The two VzBot axes compare different owners' configurations. The two RatRig axes compare size-specific community averages. Keep those four comparisons separate from evidence about changes on a single machine.

## Retrospective validation

Six additional machines come from public owner reports. The five console reports supply all 45 fitted frequencies across nine axes. The sixth supplies two saved settings, with lower confidence. All six carry `cohort: validation`. Their results were visible when selected, so they cannot support claims of blind accuracy. Follow the [physical campaign](PHYSICAL_MEASUREMENT_CAMPAIGN.md) for prospective tests.

| Machine and source | X | Y | Evidence and model limitations |
| --- | --- | --- | --- |
| [quchen, Voron 2.4r2 250](https://github.com/quchen/voron/blob/907af146a3c6f4af029693718773a3269a2265e1/buildlog.md#L1322-L1438) | MZV 48.8 Hz | 2HUMP_EI 48.6 Hz | Klipper console and dated plot paths. StealthBurner and Klicky. Center nozzle at Z 25 mm, 75 mm/s² per Hz. The toolhead mass and belt preload are estimates. |
| [bassco, Voron 2.4 300](https://github.com/bassco/klipper-configs/blob/f0f9ce93c06480ddfe6082f161c3bc6c8368121e/v24/README.md#L248-L322) | MZV 48.4 Hz | 2HUMP_EI 46.8 Hz | The two files share the 2022-06-11 timestamp. Use the stock preset for this earlier run. The separately documented Tap upgrade came later. |
| [sammcj, Ender 3 V2 Neo](https://github.com/sammcj/ender-configs/blob/c3607d34c500d4704979f568f1a8661b9bab20b8/ender-3-v2-neo/README.md#L186-L217) | EI 59.6 Hz | MZV 41.2 Hz | Klipper analysis of both axes. The build describes dual Z and direct drive. Generic bed, guide and motor properties limit the comparison. |
| [Rafi, Ender 3](https://klipper.discourse.group/t/sharper-graph-problem/11337/1) | — | ZV 42.8 Hz | The console reported all Y fits. A subsequent plot command failed. The extra printed frame support has no published dimensions. |
| [Hymar, FLSUN V400](https://www.lesimprimantes3d.fr/forum/topic/51766-flsun-v400-measuring-resonances/) | MZV 50.0 Hz | EI 57.6 Hz | Both console runs on 2024-11-14. Center nozzle at Z 25 mm, 100 mm/s² per Hz. The effector mass and belt preload come from the preset. |
| [zaker, FLSUN V400](https://www.lesimprimantes3d.fr/forum/topic/51766-flsun-v400-measuring-resonances/) | MZV 50.4 Hz | MZV 50.4 Hz | On 2023-04-06 the owner explicitly reported that repeated ADXL345 calibrations returned the same values and posted the saved block. The machine is identifiable, but the full fits and recommendations are unavailable. Keep `evidence: printer_cfg` and exclude this row from console-only comparisons. |

Use the original shaper type for each comparison. A fitted shaper frequency can differ from the resonance peak, and the five fits for one axis share a spectrum. The PrintDB reference stores the numerical tables as community-reported evidence under `references/dynamics/retrospective-shaper-measurements-six-printers`.

### Results on the six additional printers

The December 13 run overpredicted 10 of the 11 frequencies. Signed error is
`100 × (predicted Hz / measured Hz − 1)`. Each family has only two printers.
These results identify cases worth investigating, with too little evidence to
estimate accuracy across an entire printer family.

| Printers | Axes | Mean signed error | Mean absolute error | Worst absolute error | Within 10% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Voron 2.4 | 4 | +28.06% | 28.06% | 36.07% | 0/4 |
| Ender 3 family | 3 | +12.51% | 13.77% | 36.21% | 2/3 |
| FLSUN V400 | 4 | +5.71% | 5.71% | 11.71% | 3/4 |
| All six | 11 | +15.70% | 16.04% | 36.21% | 5/11 |
| Five with console evidence only | 9 | +18.79% | 19.21% | 36.21% | 3/9 |

Giving each printer equal weight yields 14.86% mean absolute error. The
single-axis Ender 3 report then has the same weight as each two-axis report.
The [frozen calibration](../src/printsim/engine/shaper_calibration.json)
gives a CoreXY log-frequency RMS of 0.09223. Its nominal 90% single-build
range for signed error, `100 × (exp(±1.644854 × RMS) − 1)`, is −14.08% to
+16.38%. All four Voron frequencies fall outside it. Treat absolute frequency
estimates on these builds cautiously. These reports have no paired hardware
swaps, so they cannot test the uncertainty of a change between two builds.

To reproduce the console-only comparison, run the following from the project root.

```sh
uv run printsim shaper-benchmark --evidence klipper_console \
  --machine voron_24_250_quchen_202211 --machine voron_24_300_bassco_20220611 \
  --machine ender3_v2_neo_sammcj_20230312 --machine ender3_rafi_y_20231102 \
  --machine flsun_v400_hymar_20241114 --json
```

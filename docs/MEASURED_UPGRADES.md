# Estimate an upgrade from a measured baseline

Use a measurement from the original printer to estimate the frequency after a hardware change. PrintSim simulates both builds at the same position, multiplies the measured starting frequency by the simulated frequency ratio and displays both estimates. The adjustment only applies to this frequency. It leaves hardware parameters, acceleration limits, print simulation and optimizer rankings unchanged.

## Studio

1. Load the original printer and select **Set baseline**. Edit a part or apply an upgrade.
2. Open the top-bar **Compare** drawer → **Use a measured baseline**. Select the excited axis and the frequency being compared. A spectrum peak and an MZV fit can be quite different.
3. Select a Klipper resonance CSV or a raw accelerometer log from the original build. Alternatively, choose **Enter Hz** and enter the original measured value. A configured filter value is useful only if it is known to come from that measurement.
4. Select **Estimate frequency**. Compare the measured baseline, modeled pair and adjusted candidate. **Copy Markdown Trade Study** includes the estimate. The last successful reading can be reused for the same pinned printer and nozzle position during this session. **Clear reading** removes it.

Keep the same physical printer, probe location, sensor mounting, excitation and firmware settings. Studio uses the current nozzle position and simulation settings for both builds. The solver checks architecture, resolved accelerometer source, firmware rule and relevant fit settings. It cannot infer machine identity or the test setup from an arbitrary CSV. Recheck the peak on the overlay if the dominant mode changes.

## CLI and API

```sh
uv run printsim compare-measured before.yaml after.yaml --axis x --csv resonances_x.csv --observable MZV
uv run printsim compare-measured before.yaml after.yaml --axis y --measured-hz 49.2 --observable RAW --json
```

The CLI uses the center nozzle position. Native and browser engines support `POST /api/upgrades/measured` with `baseline_spec`, `candidate_spec`, `axis` (`X` or `Y`), `observable` and exactly one of `csv_text` or `measured_hz`. Optional settings are `toolhead_rel_pos`, `position_ref`, `filament_id` and `panel_mesh_n`.

`RAW` means the peak of the firmware-normalized spectrum used for fitting. The reader accepts raw acceleration or processed PSD files and analyzes through 200 Hz. For a named fit the same filter is read from each spectrum, even if the recommended type changes. Both simulations use the automatic calibration procedure on copies of the specs. This preserves Klipper's frequency selection rules regardless of which shaper is enabled for printing. A missing fit stops the comparison.

## What the historical data supports

Let the modeled frequencies be 80 and 100 Hz, and the measured starting frequency be 100 Hz. The model predicts a 25% gain, so the adjusted estimate is 125 Hz. This works exactly if both simulations have the same proportional bias. A shift between modes or a changed sensor response can make the correction worse.

In the December 13 [benchmark](SHAPER_EVIDENCE.md), 44 comparisons across ten identified printers had a measured baseline and candidate on the same axis with the same named filter. One candidate axis appears twice. Only the original reading enters the adjustment. The following numbers score against the subsequent measurements.

| Retrospective sample | Comparisons | Original mean absolute error | Adjusted mean absolute error | Improved |
| --- | ---: | ---: | ---: | ---: |
| Same filter | 44 | 6.06% | 4.28% | 28 |
| Same filter and firmware selection rule | 42 | 6.11% | 3.71% | 28 |

Giving each printer equal weight on the 44 comparisons changes the error from 6.93% to 4.92%. Eight printers improved on average. The largest deterioration was a Y comparison with a changed firmware rule (9.68% to 23.75%). Even with the same rule a cold retensioning comparison rose from 1.62% to 10.43%. Forty comparisons used MZV. There is little evidence here for other filters and none for transferring raw peaks. These historical results do not establish blind accuracy or guarantee a gain on another machine.

To reproduce the analysis using the reported frequencies, run the following from the project root.

```sh
uv run printsim shaper-benchmark --json > /tmp/shaper-results.json
uv run python scripts/check_measured_upgrades.py /tmp/shaper-results.json --details
```

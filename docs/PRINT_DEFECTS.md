# Inspect visible print defects in Studio

Select **Print** above the 3D view to preview the current printer and filament. With no custom G-code, Studio uses a calibration cube. In **Engineer → G-code**, select **Open file** for plain-text G-code up to 8 MiB or paste slicer output. Select **Run Print Sim** after loading or editing. Only the parsed extrusion path appears.

For a first run, use **Try example**. Follow the [two-layer exercise](USER_GUIDE.md#practice-with-two-layers) to see how acceleration changes the predicted corner offset at the same speed. Select an underlined G-code line in the preview to jump to that move in the editor. **Use cube → Replace → Run Print Sim** returns to the built-in cube. Keep a separate copy of your file. Saved builds and settings omit G-code longer than 100,000 characters.

## Choose the motion to test

The two buttons show acceleration in mm/s² before you switch. **Configured** uses your printer’s **Max Accel**. **Recommended** uses **Achievable Max Accel** from Overview, even when it is higher. Select it to see which limit sets the value (input shaper, motor or belt) and how far it is above or below your setting. Select the underlined limit to open the guide’s live comparison. Press **Escape** to return to the same print. If the two values agree, Studio says so. A stalled drive has no usable recommendation.

| Mode | Calibration cube | Custom G-code |
| --- | --- | --- |
| **Configured** (default) | Requests the printer's maximum configured speed and acceleration on the print moves. No automatic flow cap. | Keeps slicer feed, extrusion and acceleration commands subject to configured limits. |
| **Recommended** | Uses the modeled acceleration. Wall and infill speeds are chosen separately, up to 220 and 320 mm/s respectively. | Uses the modeled acceleration as the ceiling. Lower acceleration commands such as `M204 S900` and slower feed rates still apply. |
| **Stress test** | Enter acceleration, speed and flow, then select **Run stress preview**. | Replaces those same targets on extrusion moves. Coordinates, source lines, travel settings, retractions and dwell commands are preserved. |

**Read across Caps and Peaks.** Caps (or Stress test **Targets**) are the preview settings. Peaks are the highest tangential acceleration, speed and flow demand reached on simulated extrusion moves. These can occur on different moves. Short paths, Z limits or a lower slicer command can keep a peak below its cap. Stress test can exceed configured XY limits and changes the amount of material commanded per millimetre.

**Why can higher acceleration take longer?** Recommended still caps speed at the lower of the configured and motor limits. Each extrusion move also has a speed cap based on 98% of modeled hotend capacity and the volume per millimetre of that move. The cube can accelerate harder and print at a lower speed. Compare the estimated time and peak speed in the same preview.

Try the stock presets with PLA, the nozzle centered and no G-code loaded.

| Printer | Configured | Recommended | What to look for |
| --- | ---: | ---: | --- |
| [Siboor Trident AWD 300](../examples/siboor_voron_trident_awd_300.yaml) | 14,000 mm/s² | 14,900 mm/s² | Acceleration rises by 900 mm/s². Peak print speed falls from 450 to about 215 mm/s. |
| [LDO Trident Rev D](../examples/ldo_voron_trident_revd_300.yaml) | 7,500 mm/s² | 5,400 mm/s² | Peak corner offset falls from about 138 to 109 µm. Some corners still exceed a 100 µm tolerance. |

**Preview only.** All modes use the same printer, input shaper and physical checks. The dashboard keeps scoring its **Reference cube** at the lower of configured and achievable acceleration, or your **Configured** G-code. Switching previews leaves the build, source file, history and comparisons intact. No changes are sent to a printer.

Studio remembers both previews while you compare the same build and job. If a connected engine returns a different acceleration cap from Overview, Studio hides that map. Check that Studio and the engine are up to date, then select **Retry**. A **peak** below the cap is a normal result on many paths.

## Read the map

Studio draws the print over the printer hardware so the carriage and panels cannot hide the path. The printed layers can still occlude one another. Studio keeps the visible print between the toolbars as you resize the window. Manual orbit, pan or zoom pauses automatic framing. Select **Fit print** to frame the visible layers and resume automatic framing.

Move **Through layer** to reveal the print from the bottom up. The white square marks the largest value in the displayed paths for the selected channel. Use its layer and G-code line to find the corresponding move in your slicer. Job totals always cover the full simulation. Ringing, Dimensions and Flow use a continuous scale from zero to the job maximum, including values below the warning threshold. The scale stays fixed while scrubbing layers. Compare the numeric scales between runs since the same color can represent different magnitudes.

| Channel | What the colors show | What the white square marks |
| --- | --- | --- |
| Surface | Red portions exceed modeled hotend flow capacity. Purple indicates a possible step skip, slip or stalled move. Blue identifies layers with too little cooling time. Overlapping colors take priority in this order. | Start of the longest over-capacity interval on one displayed move |
| Ringing (default) | Each move is colored by its entry amplitude. A thicker line marks the portion above the 15 µm visibility threshold. Vibration can carry into subsequent moves. | Largest entry amplitude |
| Dimensions | Squares show local corner offsets. Larger squares exceed the selected tolerance of 20, 50, 100 (default) or 200 µm. | Largest local offset at the start of the outgoing move |
| Flow | Each move is colored by its peak commanded flow in mm³/s. Compare the scale to the displayed hotend capacity. | Start of the move with highest demand |

## How to interpret the estimates

**Ringing distance.** The simulator carries a decaying vibration envelope through the sequence of moves, including travel and dwell. Its amplitude on entering a move is the larger of the residual envelope and the junction excitation. At an entry amplitude `A` above the threshold `A_min`, the time to fall below that threshold is `ln(A / A_min) / (2π ζ f)` for damping ratio `ζ` and modal frequency `f` in Hz. The simulator integrates the motion profile over that time, capped at the move duration. The default 15 µm threshold is a visibility heuristic. Lighting, material and wall orientation affect the actual appearance.

The X and Y **90% decay** distances are separate reference values evaluated at the mean extrusion speed. Each equals `mean_speed_mm_s × ln(10) / (2π ζ f)`. The job's visible length sums the thick portions at the actual simulated speeds. Neither quantity gives the spacing between individual ripples.

**Surface risk.** The flow test compares peak volume demand to 103% of the modeled hotend capacity. For proportional extrusion, the crossing speed equals that capacity with margin divided by commanded volume per millimetre. On a trapezoidal acceleration ramp the first crossing is `max(0, (v_limit² − v_entry²) / (2a))` millimetres from the move start. The red interval runs only while the limit is exceeded. Cooling uses the simulator's minimum layer time based on fan flow. A short layer or a drive limit violation is a risk indicator. The model does not resolve individual gaps, droop or the position of a skipped step.

**Dimensional error.** The corner estimate combines the input shaper's smoothing with the modeled turn angle and any corner blending. It gives an unsigned local path offset in µm. Tolerance changes the size of markers and the count of corners strictly above that value. The shaper and print score retain their 120 µm smoothing criterion. This estimate cannot establish final part tolerance, shrinkage, warping or hole diameter.

## Data and limits

Native Studio and the browser worker share [`POST /api/print/preview`](../src/printsim/engine/print_preview.py). Supply `spec`, optional `gcode_text`, filament and pose settings, and `mode` (`configured`, `recommended` or `stress`). Omit G-code for the cube. Stress requires all three targets, each at least 0.01 in its stated units, with maxima of 1,000,000 for `accel_mm_s2`, 5,000 for `speed_mm_s` and 1,000 for `flow_mm3_s`. The other modes reject overrides.

The response contains only `virtual_print`. For a feasible Recommended preview, `limits.accel_mm_s2` equals the solve’s `motion_limits.achievable_max_accel_mm_s2`. Read `limits.peak_accel_mm_s2` for the achieved peak. The reference cube in `/api/simulate` retains the `recommended` mode tag for compatibility. Check its acceleration cap before reusing it as a preview. `corner_exceedances` gives counts for the whole job before sampling, keyed by tolerance in µm. [The G-code simulator](../src/printsim/gcode/simulator.py) also reports `ringing_visible_threshold_um`, `corner_smoothing_limit_um` and the following segment fields.

- `ringing_entry_um` includes residual vibration. The older `ringing_amplitude_um` is the new excitation only. `ringing_visible_length_mm` starts at the move origin.
- `underextrusion_start_mm` and `underextrusion_length_mm` describe the over-capacity interval measured along the move. `cooling_warning` identifies extrusion on a short layer.
- `corner_smoothing_um` applies at `start_mm`. The independent `defects` list preserves concurrent warnings even when a single color takes precedence.
- `peak_volumetric_flow_mm3_s` gives the maximum instantaneous demand on the move. `volumetric_flow_mm3_s` gives the mean.

The 3D strokes and markers use fixed screen widths for legibility. Their thickness has no physical scale. For S-curve timing and spline blends the reported intervals use a trapezoidal approximation along the commanded path. Studio labels these with **Approximate spans**. Motion infeasibility, partial command coverage and out-of-bounds paths also appear in the readout.

The default API response samples large jobs at up to 1,500 moves, preserving fault examples and extrema. Gaps in a sampled preview can be omitted moves. Studio never connects disjoint samples. Legacy reports may contain only whole-move flags. Run the simulation again to obtain physical intervals.

Analytical checks in [test_gcode_wave1.py](../tests/test_gcode_wave1.py) cover ramp crossings, exponential ring-down, subdivided walls and corner localization. [Preview tests](../tests/test_print_preview.py) cover machine limits, flow, jerk, source preservation and native/browser parity. Studio tests cover [maps](../web/scripts/print-defects.test.mjs) and [preview requests](../web/scripts/print-modes.test.mjs).

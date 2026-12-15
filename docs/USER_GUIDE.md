# How to use PrintSim Studio

[Open Studio](https://jumpybeetroot.github.io/PrintSim/) · [Illustrated PDF](../output/pdf/PrintSim-Studio-Guide.pdf) · [Fillable worksheet](../output/pdf/PrintSim-Comparison-Worksheet.pdf) · [Use your own printer](#use-your-own-printer) · [Save or share](#save-or-share)

**What limits your printer, and would a change help the part you print?** Start with a stock Trident. Find its acceleration limit, try a gantry upgrade and time the same part on both machines. If your printer moves the bed in Y, try the [moving-bed example](#try-a-moving-bed-printer).

This guide covers PrintSim 0.11.0. Studio changes a virtual printer and sends no commands to your machine. The numbers below are model estimates. You can do every practice exercise without a printer, a configuration file or a slicer.

**For a first run**, open Studio, choose **LDO Voron Trident Rev D (300)** and keep the stock settings. In **Guided**, select **Higher Accel → Use configured 7,500 mm/s² → See my limits**. Look for **5,400 mm/s²** and **Y Shaper-Limited**. Select **Explain result** to see what sets the limit and where to look next.

| What do you want to do? | Start here |
| --- | --- |
| Get oriented | [Choose a printer](#choose-a-printer) · [Find a tool or setting](#find-a-tool-or-setting) · [Use your own printer](#use-your-own-printer) |
| Read a result | [Choose a goal](#choose-a-goal) · [Find the acceleration limit](#find-the-acceleration-limit) · [Try a moving-bed printer](#try-a-moving-bed-printer) |
| Investigate ringing | [Watch the machine move](#watch-the-machine-move) · [Read the shaper graph](#read-the-shaper-graph) · [Isolate belt flexibility](#isolate-belt-flexibility) · [Check a measurement](#check-a-measurement) |
| Decide whether an upgrade is worthwhile | [Try a gantry upgrade](#try-a-gantry-upgrade) · [Check uncertainty](#check-uncertainty) · [Set a budget](#set-a-budget) |
| Inspect the machine | [Move the nozzle](#move-the-nozzle) · [Frame and panels](#frame-and-panels) · [CoreXY belts](#corexy-belts) · [Bed and Z axis](#bed-and-z-axis) |
| Check a part before printing | [Inspect corners and ringing](#inspect-corners-and-ringing) · [Practice with two layers](#practice-with-two-layers) · [Use your own G-code](#use-your-own-g-code) · [Check extrusion flow](#check-extrusion-flow) |
| Decide whether to spend money | [Compare print times](#compare-print-times) · [Export a parts list](#export-a-parts-list) · [Record a test](#record-a-test) |
| Keep your work | [Save or share](#save-or-share) · [Repeat from the command line](#repeat-the-test-from-the-command-line) · [Troubleshoot](#if-something-looks-wrong) |

## Choose a printer

1. Open [PrintSim Studio](https://jumpybeetroot.github.io/PrintSim/) or [start a local copy](../README.md#quickstart). If it restores a previous build, use a private window to try the stock example without disturbing your work.
2. In **Choose Your Printer**, search for `LDO Trident 300`. Select **LDO Voron Trident Rev D (300)** and click **Use this printer**. Skip the Klipper import for this exercise. If the list is empty, select **Show all printers** to clear the search.
3. Choose **Guided** in the top bar. **Change** under **Your machine** reopens the chooser. **How to use Studio (PDF)** opens the printable guide in a separate tab.

![The printer chooser with the LDO Voron Trident Rev D (300) selected and Use this printer at bottom right.](images/studio-guide/choose-printer.jpg)

On a wide screen, edit the printer on the left, inspect it in the center and read results on the right. On a phone, switch between **Design**, **3D View** and **Results**. Drag to rotate, scroll to zoom and click a part to inspect it. **Reset View** brings the machine back into view.

## Find a tool or setting

Open **Guide** in the top bar or press **?** outside a text field. Search for a symptom like `ringing`, a result like `Y Shaper-Limited` or a question like `How long will my print take?`. Select a topic or press **Enter** for the first topic. On a phone, tap **Topics** to browse.

The guide shows readings from the current simulation. Choose **Next** or **Previous** to follow the exercises in PDF order. **Illustrated steps** opens the matching page with screenshots.

To try a step, use a button below the instructions. A mode name on a button tells you the workspace will change. Reopen **Guide** to return to the same topic.

<img src="images/studio-guide/guide.jpg" width="760" alt="The First simulation guide shows the Trident’s configured and estimated acceleration, steps to follow and buttons to open setup and results.">

| Mode | When to use it |
| --- | --- |
| **Guided** | Start with a kit, describe your changes, pick a goal and compare parts. |
| **Standard** | Inspect the vibration spectrum under **Shaper**, examine the assembly and review costs under **BOM**. |
| **Engineer** | Run a CoreXY belt simulation, examine the bed under **Deep** or preview your own **G-code**. |

Try searching for `belt tension` in **Guide**. Choose **CoreXY belts** to try the exercise, or **Belt Tension (N / Hz)** under **Jump to a setting** to inspect the control. If the only matches are settings, **Enter** focuses the first one. Press it again to open that control.

<details>
<summary>See the exercise and setting together</summary>

<img src="images/studio-guide/search-belt.jpg" width="760" alt="The search for belt tension shows the CoreXY belts exercise alongside a direct shortcut to Belt Tension and an Engineer shortcut to Assembly Faults.">

</details>

For a longer list of controls, use **Find** in the top bar. Select a match to open its section and highlight the control. Check the value before editing.

<img src="images/studio-guide/find.jpg" width="500" alt="Find shows the matching belt tension setting and the section where it lives.">

| Keyboard shortcut | Action |
| --- | --- |
| **?** / **Esc** | Open the guide / close the current dialog |
| **Ctrl + K** or **⌘ + K** | Find a setting |
| **R** | Reset the camera |
| **F** on wide screens | Hide or restore the side panels |
| **Ctrl + Z** or **⌘ + Z** | Undo the last printer edit outside a text field |

## Use your own printer

1. [Save your current build](#save-or-share). Choosing another printer replaces the working machine, baseline and undo history. Pick the closest kit and build size.
2. If you use Klipper, select **Have Klipper? Import printer.cfg…**. Try **Load Sample Config** on the stock Trident. The preview finds 10 settings, changes three and lists eight missing items. **Configured max acceleration** would rise from 7,500 to 12,000 mm/s². This says what the file requests. It tells you nothing yet about the achievable limit.
3. Select **Cancel** to leave the stock build alone. For your own file use **Choose printer.cfg…** or paste the text. Check **Before → After** and the missing items. A frequency saved under `[input_shaper]` may be an old setting. [Check it against a measurement](#check-a-measurement). Select **Apply Imported Config** when the preview matches your intended changes.

![The Klipper sample changes configured acceleration, XY motor current and input shaper. The summary lists hardware details that still need checking.](images/studio-guide/import-summary.jpg)

In **Guided**, choose the filament you use. Under **What changed from the kit?**, edit the sections that differ from the preset, or select **Detailed setup** for step-by-step questions.

| Section | Check against your machine |
| --- | --- |
| **Frame & Panels** | Frame profiles, braces, enclosure and panel attachment |
| **Motion & Belts** | Gantry layout, rails, belt width and pretension |
| **Toolhead & Hotend** | Moving mass, toolhead, nozzle and hotend |
| **Bed & Z-Axis** | Bed material, plate thickness and support arrangement |

Review belt tension and moving mass even after importing a configuration. Wait for the result to update, [save a named copy](#save-or-share) and select **Set baseline**. This makes your machine the reference for later comparisons. Use the stock build for the examples that follow.

## Find the acceleration limit

1. On the stock kit keep **PLA (Standard High-Speed)**. Select **Higher Accel** and choose **Use configured 7,500 mm/s²**. You can type another target or leave the field blank to see the limit without a target.
2. Select **See my limits**. Wait for the result in **Overview**. The hosted site downloads its simulation engine on first use.
3. Click **Set baseline** in the top bar to pin this printer as your reference. Leave it pinned while you test changes.

![Guided Studio with the acceleration target on the left, assembled printer in the center and Y-axis limit on the right.](images/studio-guide/studio.jpg)

| Reading | Stock example | Meaning |
| --- | ---: | --- |
| Target | 7,500 mm/s² | What you want to achieve |
| Configured | 7,500 mm/s² | What the printer settings allow |
| Achievable | 5,400 mm/s² | Estimated limit after accounting for the shaper, motors and belts |
| Shortfall | 2,100 mm/s² | How far the estimate falls below the target |

<img src="images/studio-guide/accel.jpg" width="335" alt="Overview identifies the Y shaper as the limit and suggests checking belt tension and toolhead mass.">

**Y Shaper-Limited** means the Y-axis input shaper sets the ceiling in this run. Input shaping adjusts the timing of motion to reduce ringing. Increasing acceleration also increases how much the filter smooths corners. Studio limits the estimate when that smoothing reaches its threshold. Raising the target alone leaves the printer settings unchanged.

Select **Explain result**. Read the row marked **limit**. The three bars start at zero and share the same scale in mm/s². The shaper sets the estimate at 5,400, well below the belt limit of 16,733 and the motor limit of 30,972.

<img src="images/studio-guide/motion-limits.jpg" width="542" alt="The three limits in mm/s². Shaper is the lowest at 5,400. Motor is 30,972 and belts are 16,733.">

For a motor limit, check that drive current and motor data match the machine. For a belt limit, verify width and pretension. For the Y shaper here, [watch the vibration](#watch-the-machine-move).

## Choose a goal

Use **Edit goal** to ask another question about the same build. Choose a goal and select **See my limits**. These are the stock Trident readings with PLA and the nozzle at Center. Use **Explain result** for the matching instructions on your printer.

| I want to… | Guided goal | What to look for | Where to go next |
| --- | --- | --- | --- |
| Check an acceleration target | **Higher Accel** | 5,400 mm/s² achievable against a target of 7,500 | [View vibration](#watch-the-machine-move) |
| Investigate ripples after a corner | **Less Ringing** | Y at 41.3 Hz and X at 59.9 Hz | [Shaper graph](#read-the-shaper-graph) |
| Find where the frame bends | **Stiffer Frame** | Y acceleration gives 20.8 µm of flex. Gravity adds a separate 27.6 µm of sag. | [View flex](#frame-and-panels) |
| Compare performance per dollar | **Best Value** | $24.80 per Hz for the entire machine | [Bill of materials](#export-a-parts-list) |
| Check a slicer speed | **Higher Flow** | 17.6 mm³/s capacity at the example settings | [Test a speed](#check-extrusion-flow) |

Return to **Higher Accel** for the gantry test. To check whether an acceleration gain shortens your actual job, [time the same G-code on both builds](#compare-print-times).

## Try a moving-bed printer

Try this in a separate window with a fresh session or save the Trident before switching. In **Choose Your Printer**, search for `Bedslinger` and select **Generic Bedslinger 220**. The bed travels in Y. Its mass matters when you investigate Y-axis motion.

1. Choose **Higher Accel**, type **5000** and select **See my limits**. The Y shaper estimate is **5,300 mm/s²**, giving 300 mm/s² of modeled headroom. **Configured below target** flags a separate limit. The printer configuration is **4,500 mm/s²**, or 500 below the target.
2. In **Optional comparisons**, select **9 mm 2GT Y-axis belt**. The preview changes the Y resonance from 40.6 to 42.6 Hz and raises the estimate to **5,800 mm/s²** for **+$2.65** in total build cost. The configured limit stays at 4,500. Check the configuration before buying parts.
3. Leave the option unapplied. Choose **Less Ringing** to compare Y with X at 63.4 Hz. Check the bed mass and Y belt against your hardware. **Shaper**, **Print**, individual upgrades and **BOM** still work. The CoreXY belt simulation and budget search are unavailable on this layout.

| Generic Bedslinger 220 | Preview of the wider Y belt |
| --- | --- |
| ![A printer with an open frame and moving bed in the 3D view.](images/studio-guide/other-3d.jpg) | <img src="images/studio-guide/moving-belt.jpg" width="308" alt="A 5,000 mm/s² target has modeled headroom but exceeds the configured acceleration. The wider belt raises the estimate by 500 mm/s²."> |

Return to the stock Trident and the **7,500 mm/s²** target before continuing.

## Watch the machine move

1. In the **Higher Accel** result, select **View vibration** to go straight to the limiting mode. You can also select **Vibration** above the 3D view (**Modal** in Standard and Engineer). A *mode* is a pattern of vibration at a particular frequency.
2. Expand **Mode controls** if needed. Switch between **M1** and **M2**. Watch which direction the beam and toolhead move. Use **Pause** or **Toolhead Focus** to isolate the motion. **Focus Limiting M2** returns to the mode that matters most for this example.
3. Compare **Global Motion** with **Relative to Bed**. The latter shows motion relative to the part. **Motion Amp** exaggerates the animation so small movements are visible. Choose **Hide controls** to see more of the machine. The compact readout keeps the structural and axis frequencies visible.

| Vibration on a wide screen | 3D View on a phone |
| --- | --- |
| <img src="images/studio-guide/mode.jpg" width="500" alt="The Trident in vibration mode with structural mode M2 selected."> | <img src="images/studio-guide/phone-vibe.jpg" width="250" alt="Collapsed mode controls leave room for the machine and readouts on a phone."> |

## Read the shaper graph

Select **Guide → Vibration and ringing → Shaper graph** or choose **Standard** and open **Shaper** in Results. Keep the nozzle at **Center** and the model on **Full Machine**. The graph opens on the limiting axis. On the stock Trident, check that **Y Axis** is selected.

<img src="images/studio-guide/axes.jpg" width="326" alt="The selected Y axis has a 41.0 Hz peak and a 42.7 Hz MZV fit. X has a 60.0 Hz peak and a 61.9 Hz MZV fit.">

Under **Klipper Input Shaper (PSD)**, the power spectral density graph shows where vibration concentrates. The blue curve is the simulated response before shaping. The green curve shows what remains after shaping. The vertical marker shows the selected filter frequency.

<img src="images/studio-guide/spectrum.jpg" width="326" alt="The readout below the Y spectrum shows the primary peak at 41.0 Hz. The MZV marker sits just to its right at 42.7 Hz.">

Select **→** next to **1/3 · Primary peak**. The readout changes to **2/3 · Shaper (MZV)** at 42.7 Hz. Use **←** to go back. You can also focus the chart with **Tab** and use the arrow keys, or open **Salient peaks & limits (table)** for the exact values.

**Why do the frequencies differ?** Each view answers a different question.

| Reading on this Trident | What it describes |
| --- | --- |
| M2 at 48.6 Hz | The structural mode in the 3D view, with the belts locked |
| Y at 41.3 Hz | The axis resonance estimate in Overview, which includes belt flexibility |
| Primary peak at 41.0 Hz | The strongest point on the simulated Y spectrum |
| MZV at 42.7 Hz | The fitted frequency shown on the Shaper graph |

Switch to **X Axis** and look for the 60.0 Hz peak and 61.9 Hz MZV fit. Expand **Shaper choice and diagnostics** for the selected axis. A close call means a small change could switch the recommended filter. Choose **Both (X+Y)** to compare the spectra, then return to **Y Axis**.

### Isolate belt flexibility

If the shaper sets the limit, why check the belts? Belt flexibility affects the vibration that the shaper has to control. You can see how much that assumption matters by changing the model while keeping moving mass constant.

1. Open **Guide → Vibration and ringing → Shaper focus**. Start with **Full Machine**.
2. In the lower grid select **Belts & Idlers** once. Check that it says **RIGID** and that the other five parts say **ON**. The **Belts only** preset does the opposite. It keeps the belts flexible and treats the other five parts as rigid.
3. After the simulation updates, open **Guide → Acceleration limits**. The belt row now says **Excluded**. The estimated shaper limit rises to **18,300 mm/s²**. This is a hypothetical result for rigid belts. A real belt upgrade still has flexibility.
4. Choose **Shaper focus → Full Machine**. Check that all six parts say **ON** and the estimate returns to **5,400 mm/s²**. Restore this state before comparing parts or measurements.

| One rigid subsystem | How the result changes |
| --- | --- |
| <img src="images/studio-guide/isolated.jpg" width="336" alt="Belts and Idlers is the only rigid subsystem in the lower grid."> | ![Guide marks the belt limit as excluded. The shaper limit rises to 18,300 mm/s² and the motor limit stays at 30,972.](images/studio-guide/isolated-limits.jpg) |

### Check a measurement

1. In **Shaper**, expand **Measured ADXL345 / Shake&Tune CSV Overlay**. Try **Load Sample ADXL**, then **Compare Measured vs. Simulated**. The sample is practice data. It gives you two axes with opposite errors to investigate.
2. Read the strongest peak on each graph. Subtract simulated from measured. A positive number means the sample peaks at a higher frequency.

| Axis | Sample peak | Simulated peak | Difference |
| --- | ---: | ---: | ---: |
| X | 54.0 Hz | 60.0 Hz | −6.0 Hz (−10%) |
| Y | 46.0 Hz | 41.0 Hz | +5.0 Hz (+12%) |

<img src="images/studio-guide/overlay.jpg" width="320" alt="Y-axis overlay with the sample peak at 46 Hz, simulated peak at 41 Hz and separate MZV fits at 47.8 and 42.8 Hz.">

The overlay reports a simulated MZV fit of **42.8 Hz**. The main Shaper graph displays **42.7 Hz**. Both show the same simulated **41.0 Hz peak**. Use that peak when comparing with the sample’s 46.0 Hz.

For your own build, load Klipper resonance files or raw ADXL345 CSVs in the matching X and Y fields. Match nozzle position, sensor mount and machine setup to your measurement. Compare shapes as well as peaks. Check the moving mass, belt pretension and assembly assumptions one at a time. One offset cannot identify a particular loose part. To use a reading from the original machine to estimate an upgrade, see [Check uncertainty](#check-uncertainty).

## Move the nozzle

Open **Guide → Nozzle position → Move Head**. You can also use **Move Head** above the 3D view. This changes the nozzle position in the model. Select a preset, drag the dot on the bed or use the X, Y and Z sliders. The rear of the bed is at the top of the pad.

1. Choose **Center**. Read **Clearance at Pose**, then scroll down to **Input Shaper Here**. Record X and Y separately.
2. Try **Front-L**. Wait for the new result. The modeled Y frequency increases slightly. **Open Shaper** takes you to the full graph for this location.
3. Try **Rear-R** on the stock Trident. The model flags **XY Rear**. Review the nozzle offset, gantry location and rear mount geometry before using the result. A clearance warning in a model alone cannot establish that the real machine collides.
4. Choose **Center** again. Confirm **5,400 mm/s²** before continuing. Use the same position for both builds in a comparison.

| Position at Z = 125 mm | X, Y coordinates | Minimum clearance | X / Y resonance | Estimated limit |
| --- | --- | ---: | --- | ---: |
| Center | 150, 150 mm | +56.0 mm | 59.9 / 41.3 Hz | 5,400 mm/s² |
| Front-L | 0, 0 mm | +26.0 mm | 59.7 / 41.7 Hz | 5,500 mm/s² |
| Rear-R | 300, 300 mm | −26.5 mm | Check geometry first | — |

| Front-left corner | Rear-right warning |
| --- | --- |
| <img src="images/studio-guide/move-front.jpg" width="300" alt="Front-left pose with a modeled clearance of 26 millimeters and an acceleration estimate of 5,500."> | <img src="images/studio-guide/move-rear.jpg" width="300" alt="The rear-right pose marks the rear XY mount in red and asks for a clearance check."> |

**Clear** applies only to the modeled parts at the selected location. Checking three positions leaves the path between them untested. On a Delta, use the edge presets around the circular bed.

## Try a gantry upgrade

Return to **Guided** and **Higher Accel**. Check for the original 7,500 mm/s² target and 5,400 mm/s² result. If you skipped the first run, select **Set baseline** before editing the printer.

1. In **Overview**, find **Upgrade gantry + belts**. Open **Choose an upgrade…** and select **Monolith Printed 2WD + 9 mm 2GT belts**.
2. Wait for the preview. Expand **9 settings will change**. The rail mount, pulleys and belt tension change along with the belts. This test measures the whole package, so you cannot attribute the gain to belt width alone.
3. Select **Apply to build**, then **Compare** in the top bar. **Compare parts** on the left previews alternatives. **Compare** at the top checks the applied build against the pinned one.

<img src="images/studio-guide/gantry.jpg" width="348" alt="Monolith upgrade preview showing 9,400 mm/s², 1,900 mm/s² of headroom and a $65.18 increase in total build cost.">

| Modeled result | Stock | Monolith package | Change |
| --- | ---: | ---: | ---: |
| Achievable acceleration | 5,400 mm/s² | 9,400 mm/s² | +4,000 mm/s² |
| Limiting resonance | 41.3 Hz | 53.9 Hz | +12.7 Hz |
| Inertial nozzle flex | 20.8 µm | 18.3 µm | −2.5 µm |
| Gravity sag | 27.6 µm | 31.2 µm | +3.6 µm |
| Y moving mass | 974 g | 1,049 g | +75 g |
| Total build cost | $1,023.62 | $1,088.80 | +$65.18 |

Studio calculates changes before rounding the displayed values, which explains the last decimal in the resonance gain.

**Does the upgrade meet the target?** The estimate clears 7,500 mm/s² by 1,900 mm/s². The heavier assembly sags more under gravity even though the nozzle flexes less during acceleration. The Y shaper still limits the prediction, and the configured acceleration remains 7,500 mm/s². To see whether a specific job benefits, [compare the same print](#compare-print-times).

### Check uncertainty

In **Compare**, choose **Check uncertainty**. Both builds use the current filament, nozzle position and mesh. Read the interval as **current minus baseline**.

![Comparison drawer showing the supported acceleration gain and a 90% interval from +2,233 to +5,876 mm/s² across 24 paired simulations.](images/studio-guide/evidence.jpg)

In this run the 90% interval spans **+2,233 to +5,876 mm/s²**. Both ends favor the upgrade. The 100% win rate describes those 24 paired simulations. Real results can fall outside the interval.

- If the interval crosses zero, the model cannot clearly separate the builds. Choose **Find next measurement** to see which baseline test might help.
- For **Less Ringing**, a higher limiting resonance is favorable. For **Stiffer Frame**, a negative change favors the candidate because the uncertainty check uses combined deflection including gravity. Keep that distinction in mind when reading a panel ranking based on inertial flex alone.
- To use an original printer measurement, choose **Use a measured baseline**, match the axis and the peak or named filter, then provide a CSV or **Enter Hz**. Select **Estimate frequency**. Only that frequency is adjusted. See [measured upgrades](MEASURED_UPGRADES.md).

Select **Copy Markdown Trade Study** to keep your results. Close the drawer, select **Undo** and confirm that Overview returns to 5,400 mm/s². **Start each exercise below with the stock machine.** If you only preview a change, close the preview without applying it.

## Frame and panels

In **Guided**, select **Stiffer Frame → See my limits → Explain result**. The guide shows both load directions. The larger value on the stock printer is **20.8 µm under Y acceleration**, compared with 10.2 µm under X acceleration. Gravity causes a separate 27.6 µm of sag. One micrometer (µm) equals 0.001 mm.

<img src="images/studio-guide/flex-two.jpg" width="542" alt="The stock Trident guide shows 10.2 µm of X flex, 20.8 µm of Y flex and 27.6 µm of gravity sag.">

1. Choose **View flex** or select **Flex** above the 3D view (**FEA** in Standard and Engineer). Open **Load controls** if needed. Try **X Accel**, **Y Accel** and **XY Accel**. **+Gravity** adds weight and preload to the acceleration case.
2. Use **Callouts** and **Toolhead Focus** to locate movement. Read **Print Error** for the XY and Z displacement under the selected load. Stress is reported separately in MPa. Keep the load and reference fixed between comparisons.
3. Open **Compare parts → Compare Panels & Enclosure**. Under **Rank by**, select **Stiffer Frame**. Choose **Simulate** for any unfinished row. Check the two bolted options below and select **Compare selected (2/2)**.

| Inspect deformation under load | Compare panel choices |
| --- | --- |
| ![Flex view with nozzle and frame callouts for an XY acceleration load.](images/studio-guide/flex.jpg) | ![Bolted acrylic and aluminum panels side by side, with the stock printer pinned.](images/studio-guide/panels.jpg) |

**Why can Print Error be smaller than flex?** The frame and toolhead can bend in opposite directions. The flex comparison counts both contributions. Print Error shows the resulting movement between nozzle and bed for the selected load, where some of that motion can cancel.

| Panel set | Inertial nozzle flex | Added cost |
| --- | ---: | ---: |
| Stock clip-in acrylic with top | 20.8 µm | $0 |
| 3 mm Bolted Acrylic (With Top) | 17.9 µm | $11.68 |
| 3 mm Bolted Aluminum 5052 (With Top) | 14.5 µm | $78.62 |

The aluminum option reduces predicted flex by another **3.4 µm** over bolted acrylic and costs **$66.94** more. Compare that difference to the dimensional accuracy you need. Open **Details** to review each option. Close the comparison to keep the stock printer.

To test a different part, repeat the same steps with **Compare Frame, Bracing & Feet**, **Compare X-Beam & Linear Rails** or **Compare Toolheads**. Change one group at a time so you can tell which one helped.

## CoreXY belts

Choose **Guide → CoreXY belts → Belt simulation** or open **Engineer → Belts** in Results. This tab is available for CoreXY motion. The simulation follows individual belt spans through a move.

1. Choose **Corner**, **Fast Preview** and **Beam Yaw Off**. Click **Run Belt Simulation**. Check the speed and acceleration below the button. The example runs at 300 mm/s and the configured 7,500 mm/s².
2. Check **Span Tension** for slack. Read **Error During Move** and **Peak After Move** separately to distinguish lag while accelerating from vibration afterward.
3. Choose **Show in 3D View** to play or scrub through the move. Compare **Line X** with **Line Y** for a direction-specific problem. Rerun the same case on **Full** for finer time steps. Turn off **Show in 3D View** before inspecting the bed.

<img src="images/studio-guide/belt-run.jpg" width="350" alt="CoreXY Corner test with belt tension from 5.1 to 13.8 N and unshaped peak error of 59.2 micrometers after the move.">

Every span stays taut around the stock 9 N pretension, with tension ranging from **5.1 to 13.8 N**. The belts still stretch. The simulation predicts **197.0 µm** of lag during motion, a **59.2 µm** peak afterward and **13.9 µm** of ringing RMS (root mean square). These values describe the unshaped response. Check the [print preview](#inspect-corners-and-ringing) for the estimated effect on a printed part.

## Bed and Z axis

1. Open **Guide → Bed and Z axis → Bed report**, or choose **Engineer → Deep** in Results. Under **Static FEA, Toolhead & Thermal-Structural** find **2D MITC4 Bed Plate FEM**. This finite element model estimates how the bed plate bends on its supports.
2. Read **Plate Flatness Error** and **Rigid Tilt** separately. A plate can be flat and still be tilted. Compare the center and corner readings under **2 N Probe Deflection** to see how much the plate moves when probed.
3. Select **View 3D Bed Warp**. Use the **Valley** and **Crown/Bow** legend to locate low and high areas. Close **Bed Warp** to return to the assembly.
4. In **Guided**, choose **Bed & Z-Axis** and set **Bed Plate Thickness (mm)** to **10 mm**. Keep the plate material and supports unchanged. Return to **Engineer → Deep**, record the result and choose **Undo** to restore the 8 mm plate.

| Stock plate results | 3D bed warp |
| --- | --- |
| ![The 8 mm plate shows 31.8 µm flatness error, 7.1 µm tilt and 12.9 µm corner probe deflection.](images/studio-guide/bed-card.jpg) | ![Bed warp view highlighting valleys in blue and high areas in warmer colors.](images/studio-guide/bed.jpg) |

| Plate | Flatness error | Rigid tilt | 2 N at center | 2 N at corner | First plate mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 mm | 31.8 µm | 7.1 µm | 1.0 µm | 12.9 µm | 130 Hz |
| 10 mm | 19.3 µm | 6.1 µm | 0.7 µm | 7.6 µm | 166 Hz |

The thicker plate reduces modeled flatness error by **12.5 µm**. Tilt changes by only **1.0 µm**. If tilt is the issue you measured, check the support arrangement before deciding on a thicker plate.

## Inspect corners and ringing

With no custom G-code loaded, select **Print** above the 3D view to preview a calibration cube. Choose **Dimensions**, set **Tolerance** to **100 µm** and leave all 60 layers visible. Compare **Configured** with **Recommended**.

| Configured | Recommended |
| --- | --- |
| ![Configured cube with 959 corners above tolerance and 137.8 µm peak corner offset.](images/studio-guide/corners.jpg) | ![Recommended cube with 59 corners above tolerance and 108.8 µm peak corner offset.](images/studio-guide/corners-rec.jpg) |
| 7,500 mm/s² · 959 over tolerance | 5,400 mm/s² · 59 over tolerance |

**Compare the buttons first.** Configured shows your printer’s **Max Accel**. Recommended shows **Achievable Max Accel** from Overview. It can be higher or lower. Choose Recommended, then select the underlined **Shaper limit**, **Motor limit** or **Belt limit** to compare all three values for your build. Close the guide to return to the same preview. For example, the stock [Siboor Trident AWD 300](../examples/siboor_voron_trident_awd_300.yaml) with PLA goes from **14,000 to 14,900 mm/s²**. The LDO above goes from **7,500 to 5,400 mm/s²**.

**Read Caps, Peaks and Job peak.** Caps are the preview settings. Peaks show what the print moves reached. A higher acceleration can still take longer if the wall, infill or flow limits keep print speeds lower. In Dimensions, **Job peak** is the worst corner offset. On the LDO it drops from **137.8 to 108.8 µm**. Both runs still exceed 100 µm. Tolerance changes which corners get marked and leaves the motion and input shaper unchanged.

Move **Through layer** to reveal the path. The white square marks the largest visible value. Find **layer 2, G-code line 29** on this cube. Job totals cover the whole print. **Fit print** brings it back into view.

- **Ringing** shows oscillation after a direction change. Compare the peak and decay distance.
- **Flow** shows material demand. Compare the peak to hotend capacity, since the color scales change between runs.
- **Surface** marks excess flow demand in red, possible motion failures in purple and layers with too little cooling time in blue. Check the same move in **Flow** or **Ringing** to investigate it.

## Practice with two layers

The practice rectangle follows the same path at **120 mm/s** on both layers. Only the acceleration command changes. You can see the effect on a corner without finding a file or opening a slicer.

1. Select **Guide → Use your own G-code → G-code editor**, or choose **Engineer → G-code** under Design. Choose **Try example**. If there is already text in the editor, choose **Cancel** to keep it or **Replace** to continue. The example is for simulation only.
2. Select **Run Print Sim**. Choose **Configured → Dimensions** and **100 µm**. Move **Through layer** back to **1**. Read **Max corner error** in view, then advance to **2**. The job count includes both layers even when the second is hidden.
3. Select the **G-code line** beside the largest visible offset. Studio highlights the corresponding line in the editor. Lines 8 and 14 contain the same `G1 Y110 E1` move. Look just above each one for `M204 S3000` or `M204 S7500`, the change in acceleration.
4. Return to **Print** (on a phone, **3D View**), show both layers and choose **Recommended**. The peak falls below 100 µm. Check that **0 over in job** appears.

| Preview | Acceleration reached | Largest visible offset | Corners over 100 µm in the whole job |
| --- | ---: | ---: | ---: |
| Configured, through layer 1 | 3,000 mm/s² on layer 1 | 53.4 µm at line 8 | 3 |
| Configured, both layers | 7,500 mm/s² | 123.5 µm at line 14 | 3 |
| Recommended, both layers | 5,400 mm/s² | 89 µm at line 14 | 0 |

| Start with the example | Inspect both layers |
| --- | --- |
| <img src="images/studio-guide/practice.jpg" width="295" alt="The G-code editor with the two-layer practice rectangle and Run Print Sim."> | ![The configured preview marks three corners above 100 µm, with its peak on line 14.](images/studio-guide/sample-2.jpg) |

| Jump to the original move | Try the lower cap |
| --- | --- |
| <img src="images/studio-guide/source-line.jpg" width="270" alt="The editor selects the first layer’s Y move after following the source line."> | <img src="images/studio-guide/sample-recommended.jpg" width="270" alt="The same rectangle under Recommended with maximum offset 89 µm and zero corners over tolerance."> |

Leave the example loaded to [compare print times](#compare-print-times). To restore the built-in cube, choose **Use cube → Replace → Run Print Sim**.

## Use your own G-code

1. In **Engineer → G-code**, use **Open file** to choose plain-text G-code up to **8 MiB**, or paste slicer output into the editor. If you have binary G-code, export a text version from the slicer. Keep the original file.
2. Select **Run Print Sim** after loading or editing. Check that the preview says **Custom G-code**. **Configured** uses your printer settings. **Recommended** uses the modeled acceleration with speed and flow limits. Lower commands in the file still apply. For example, `M204 S900` can keep acceleration at 900 mm/s² even when the recommendation is higher. **Stress test** lets you experiment with your own targets.
3. Check **Dimensions**, **Ringing** or **Flow**. Isolate a problem layer, follow the underlined source line and inspect nearby moves. For generated paths such as the cube, the line number is a reference only.

Switching previews leaves your settings alone. The dashboard scores **Configured** for your file. Its **Reference cube** uses the lower of configured and achievable acceleration so comparisons stay consistent. See [Inspect visible print defects](PRINT_DEFECTS.md) for the exact limits. Save your original G-code separately. Settings omit paths over **100,000 characters**.

## Compare print times

**Does the 4,000 mm/s² increase in achievable acceleration save time on this job?** Use the stock Trident with **Higher Accel** selected. Undo any applied upgrade before starting. This comparison times alternatives against the **current build**, even if you pinned a different baseline.

1. In **Guided → See my limits**, choose **Compare all** under **Upgrade gantry + belts**. For another part, open **Compare parts** and choose a category.
2. Expand **Compare on a print**. Choose **Built-in benchmark**, then **Compare print**. Wait for the estimates to finish. Read the **Current build** and **Monolith Printed 2WD + 9 mm 2GT belts** rows.
3. Change **Print source** to **Current Studio G-code** if the practice rectangle is loaded, or use **My G-code file** to choose the same sliced part for all builds. Select **Compare print** again. Check for skipped or approximated commands below the table.

| Job | Stock | Monolith package | Time saved |
| --- | ---: | ---: | ---: |
| 40 × 40 × 20 mm benchmark, 1,520 moves | 4 min 33 s | 4 min 19.6 s | 13.4 s, about 4.9% |
| Two-layer rectangle, 10 moves | 4.5 s | 4.5 s | None at 0.1 s precision |

| Built-in benchmark | Practice rectangle |
| --- | --- |
| ![The Monolith package saves 13.4 seconds on the benchmark for an added build cost of $65.18.](images/studio-guide/study-cube.jpg) | ![The stock printer and all 14 alternatives take 4.5 seconds at the displayed precision.](images/studio-guide/study-practice.jpg) |

**Why the difference?** The upgrade raises the modeled ceiling to 9,400 mm/s². The configuration still caps the comparison at 7,500 mm/s². Flow limits some benchmark moves, and short moves may finish before reaching the requested speed. The same upgrade can have little effect on your job. Check the reason below each build name before spending money.

The timing comparison accepts plain-text G-code up to 8 MiB and 100,000 **modeled moves**. That move limit is separate from the character limit for saving a build. Estimates include programmed waits and exclude heat-up, homing and printer macros.

## Set a budget

**Compare complete builds.** Select **Best Value → See my limits**. The example divides $1,023.62 in parts by 41.28 Hz on the limiting Y axis to get **$24.80/Hz**. The calculation uses the frequency before Overview rounds it to 41.3 Hz. A lower cost per hertz favors a build when both meet your goal. Select **Bill of materials** to check the total and any missing prices.

**Plan a purchase.** To test a spending limit on a supported CoreXY printer with a 2020 frame, open **Guide → Budget and parts list → Upgrade optimizer** or **Guided → Compare parts**.

1. Enter a budget such as **200 USD** and choose **Raise acceleration**. You can also target the lower X/Y resonance or combined deflection.
2. Choose **Quick** to check uncertainty for up to two combinations with the largest nominal improvement. Select **Find upgrades**. For a more complete comparison, repeat with **Full** to check all viable combinations.
3. Open **Review parts and changes**. Compare the purchase list with keeping your current build for $0. **Apply to current build** changes the whole package. Use **Undo** to revert it.

| Search settings | Results with Quick |
| --- | --- |
| <img src="images/studio-guide/budget.jpg" width="315" alt="Upgrade optimizer with a $200 budget, Raise acceleration and the default Full search."> | <img src="images/studio-guide/budget-results.jpg" width="280" alt="The Quick search checks two options and lists parts, prices and uncertainty for each."> |

In this run, **Quick** screened 15 combinations. Seven were viable, and Studio checked uncertainty for two. Each used 12 paired samples. The optimizer ranks these options by the lower end of the estimated gain interval.

| Candidate | Estimated purchases | Predicted acceleration | Conservative gain |
| --- | ---: | ---: | ---: |
| Carbonara 20×20 beam and Printed Monolith 2WD gantry | $191.90 | 10,200 mm/s² | +3,011 mm/s² |
| Printed Monolith 2WD gantry kit | $152.13 | 9,400 mm/s² | +2,241 mm/s² |

Both exceed the target in the model. Run **Full** before treating either as the best option. To decide whether the extra $39.77 is worthwhile, check the time savings for your own part.

The optimizer counts new purchases and excludes resale credit and labor. The **+$65.18** in the gantry comparison is the difference between two total builds. You may spend more than that to replace components you already own. See [eligible packages and cost rules](UPGRADE_OPTIMIZER.md).

### Export a parts list

Open **Standard → BOM** for the bill of materials. The example stock build has **41 line items**, **7.19 m** of extrusion and an estimated total of **$1,023.62**. Review **Category Cost Breakdown** and any missing prices.

Choose **1000 mm** or **2000 mm** stock. Check **Extrusion & Structural Cut-List** for individual lengths and **Stock Bar Nesting** for how the cuts fit on bars. The example needs eight 1,000 mm bars or four 2,000 mm bars. Both leave 10.1% scrap. Select **Download CSV** to keep the list.

| Stock length and export | Cutting plan for 2,000 mm stock |
| --- | --- |
| <img src="images/studio-guide/bom.jpg" width="332" alt="BOM with stock length options, Download CSV, costs, mass, extrusion length and the first frame cuts."> | <img src="images/studio-guide/stock-nest.jpg" width="350" alt="Four 2,000 mm stock bars and 10.1% scrap. Colored sections show the individual cut lengths."> |

## Check extrusion flow

In **Guided**, choose **PLA (Standard High-Speed)** and **Higher Flow**. Enter **300 mm/s** print speed, **0.2 mm** layer height and **0.4 mm** line width. Select **See my limits**. Multiply speed by height and width to get **24 mm³/s**. The stock hotend can supply an estimated **17.6 mm³/s**, leaving a shortfall of **6.4 mm³/s**.

Try **Edit goal** and change only the speed to **200 mm/s**. Demand drops to **16 mm³/s**, leaving **1.6 mm³/s** of capacity to spare. If that speed suits your job, the stock hotend passes this check.

<details>
<summary>Optional exercise — compare hotends at 300 mm/s and time the same print</summary>

![Guided view with speed, layer height and line width inputs on the left and the flow shortfall on the right.](images/studio-guide/flow-target.jpg)

Restore **300 mm/s**, select **See my limits** and choose **Compare all** beside **Choose an upgrade**. Check **Target and budget** if the target differs from 24 mm³/s. The Dragon HF falls 0.9 mm³/s short. The Rapido 2 HF reaches 29.1 mm³/s.

![Hotend previews showing predicted maximum flow, margin to target and added cost.](images/studio-guide/compare-hotends.jpg)

Expand **Compare on a print**, choose **Built-in benchmark** and click **Compare print**. The benchmark has its own speeds.

| Hotend | Modeled benchmark time | Time saved vs. stock |
| --- | ---: | ---: |
| Stock E3D Revo Voron | 4 min 33 s | Reference |
| Rapido 2 HF | 3 min 39.3 s | 53.7 s |
| Chube Compact | 3 min 33.8 s | 59.2 s |

The Chube saves **5.5 seconds more** than the Rapido on this job. Choose **Review** beside **Rapido 2 HF** to check the mount and motion trade-off. In this example the predicted acceleration drops from 5,400 to 5,300 mm/s². Close the comparison to keep the stock build.

For a visual check on the stock cube, open **Print → Flow**. Read **Job peak** against **Hotend capacity**. Both maps contain red because each run uses its own scale.

| Configured | Recommended |
| --- | --- |
| ![Configured cube with peak demand of 47.3 mm³/s and flow warnings.](images/studio-guide/configured.jpg) | ![Recommended cube with peak demand of 17.2 mm³/s, within modeled capacity.](images/studio-guide/recommended.jpg) |

</details>

## Save or share

- **Keep a named build.** Open **Save / Load**, enter a name such as `Trident 300 stock PLA` and click **Save Build**. Use **Load** to reopen it in the same browser. Pick a new name if the button says **Overwrite**. Export the build before closing a private window.
- **Move to another computer.** In the same drawer, choose **Export Settings (.json)**. On the other computer, use **Import File (.json / .yaml)**. Check the reopened kit, filament and baseline. The drawer warns when the export includes G-code from the current build or baseline. Review it before sharing. Keep large files separately.
- **Share just the printer.** In Guided, select **Compare parts → Share link**. Include the filament, target, nozzle position and test file separately so someone else can repeat your test.

![Save Current Configuration with a named build, Save Build, Export Settings and Import File.](images/studio-guide/save-build.jpg)

## Record a test

Open **Guide → Record a test → Download worksheet only** or use the [one-page worksheet](../output/pdf/PrintSim-Comparison-Worksheet.pdf). It also appears on page 21 of the [guide](../output/pdf/PrintSim-Studio-Guide.pdf). Type into the fields in a PDF reader that supports forms and save a copy, or print the sheet. You can also copy this table into your notes.

Write down your decision rule first. For example, “I would buy the gantry if it saves 30 seconds on this benchmark and costs under $200.” The tested gantry meets the price limit, but its 13.4-second saving misses that goal.

| Record | Baseline | Candidate |
| --- | --- | --- |
| Build name, version and hardware changes | | |
| Filament, mesh, nozzle XYZ in mm and job file | | |
| Target, configured limit and achievable acceleration in mm/s² | | |
| Limiting axis and resonance in Hz | | |
| Flex, sag and worst corner offset in µm | | |
| Estimated print time and purchase cost | | |
| Uncertainty interval and measurement to check | | |

In **Compare**, select **Copy Markdown Trade Study**. Keep it with the settings, original job file and your decision.

## Repeat the test from the command line

This step is optional. If you have [the project and uv](../README.md#quickstart) installed, run the following from the PrintSim folder. It uses the same [stock Trident](../examples/ldo_voron_trident_revd_300.yaml), PLA and centered nozzle as the walkthrough.

```sh
uv run printsim evaluate examples/ldo_voron_trident_revd_300.yaml --filament pla --nozzle-mm 150 150 125
```

1. **Nozzle position** should show X 150, Y 150 and Z 125 mm, with +56.0 mm minimum clearance.
2. Under **Modal & Shaper**, look for X 59.9 Hz and Y 41.3 Hz. **Motion Envelope** should give 5,400 mm/s² achievable acceleration.
3. Change just the coordinates to `--nozzle-mm 0 0 125`. At the front-left corner, expect +26.0 mm clearance, Y 41.7 Hz and 5,500 mm/s². Compare those readings with [Move Head](#move-the-nozzle).

Positions are X, Y and Z in millimeters from the build volume origin. Without this option, the CLI centers the gantry. A nozzle offset changes where the assembly sits, so the two runs can give different vibration readings.

For a machine-readable report, add `--json --no-segments --manifest`. Look for `motion_limits.achievable_max_accel_mm_s2` and `run_manifest.numerical_settings`. The manifest records which point you centered. Use the same `--nozzle-mm` option with `printsim manifest` to get the run fingerprint separately. See the [CLI examples](../README.md#quickstart) for other printers and analysis tools.

## If something looks wrong

- **The results are still updating.** The browser downloads its simulation engine on first use. Wait for **Updating…** to change to **See my limits**. If a critical issue replaces the target, read that warning first.
- **Compare says nothing changed.** Editing a target or reviewing a part leaves the hardware unchanged. Apply an option or edit a component after setting the baseline. Selecting **Set baseline** again replaces the reference.
- **The numbers differ from the example.** Check the preset, filament, nozzle position, mesh, subsystem isolation, applied changes and loaded G-code. Model updates can also change estimates. Verify promising changes with measurements on your own printer before relying on them.
- **A tab is missing.** Switch from Guided to Standard for **Shaper**, or to Engineer for **Deep** and **G-code**. The **Belts** results tab also needs CoreXY motion.
- **The wrong print appears.** Check the source in both **Print** and **Compare on a print**. After editing G-code, run **Run Print Sim**. Use **Fit print** if the path is off screen.
- **The editing controls are hidden.** On a phone, choose **Design**. On a wide screen, press **F** to exit the expanded 3D view. Use **Find** to jump to a field.
- **A build is missing.** Named builds belong to one browser profile and site. A local server and the hosted site have separate saves. Use **Import File** with your exported JSON.

For local installation and command-line examples, see the [PrintSim quickstart](../README.md#quickstart).

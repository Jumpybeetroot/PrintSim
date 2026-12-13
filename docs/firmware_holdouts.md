# Five validation jobs for the paired firmware lab

Keep these jobs out of selection, fitting and calibration. Freeze the comparison, operating conditions and pass criteria before collecting results. After a design change informed by these jobs, reserve new paths for another blind check.

`printsim.sil.firmware_holdouts.motion_jobs()` returns three absolute XY batch programs. `print_jobs()` returns two slicer-style XYZE programs. Feed each print program to `firmware_print.prepare_print(code, spec=spec)`, replay `window.xy_gcode`, then call `score_print(window, run["samples"])`. Only the reconstructed XY commands and dwell times enter the paired Kalico host.

| Job | What changes along the path | Stock replay (ms) |
| --- | --- | ---: |
| bowtie | The closed contour crosses itself away from the vertices. Both diagonals visit the crossing at different times. | 342 |
| stair | Ten alternating horizontal and vertical legs grow in X and shrink in Y at changing feed. | 369 |
| fan | Five unequal spokes repeatedly revisit one pivot. Near-diagonal legs produce small travel on alternating belts. | 356 |
| islands | Two disjoint triangular perimeters wind in opposite directions. The requested width spans 0.36–0.54 mm. | 594 |
| slots | Two open U-shaped strokes reverse orientation. A straight leg widens as feed rises from 50 to 100 mm/s. The second stroke narrows as feed falls. | 616 |

The times include the 100 ms settling window on the reference machine at 1 kHz sync. They describe simulated motion time. The validation run used stock settings, sampled drives, nonlinear mechanics, a shared supply, automatic table polarity and 8 kHz metrology. All five programs fit inside 180 × 180 mm and both boards learned the table sign in every case.

## Deposited volume

Both print programs use a single 0.2 mm layer and relative extrusion. Each moving leg requests a rectangular section with filament travel equal to leg length times width times layer height divided by the cross-sectional area of 1.75 mm filament. Each stroke ends with a 0.35 mm retraction. After travel to the second seam the same length is restored before deposition resumes. The source requests about 2.0363 mm³ on the islands and 1.8960 mm³ on the slots. These are synthetic slicer commands. The material model schedules E along the nominal path and estimates deposition on the simulated trajectory. It does not measure hardware pressure or execute a real extruder driver.

## Verifying the fixtures

The SHA-256 of the UTF-8 source programs concatenated in table order is `89070b49375304fa6d9fa46b25aaec03c681dde3c6b14bdfdd1cab889d67fa6b`.

Run `uv run pytest tests/test_firmware_holdouts.py -q --tb=short` from PrintSim. The checks compare relative XY paths with earlier training, validation and print fixtures, recover widths from the parsed E values, verify two seam starts and check volume balance. Paired tests also check that nominal speed increases and decreases within depositing legs. Those five tests skip when the paired Kalico checkout or simulator toolchain is unavailable.

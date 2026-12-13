# Blind CoreXY motion challenges

These seven jobs exercise motion that did not appear in the original square, oblique path, octagon, axis reversals or comb. Fix the jobs, seed, machine conditions and scoring rules before evaluating a controller. Replay **all** jobs on the same captured inputs for both sides of a comparison. If a result influences controller design, treat that corpus as development data and reserve new geometries for the next blind check. Different seeds produce variations of the same seven families.

```python
from printsim.sil.firmware_challenges import challenge_jobs

jobs = challenge_jobs(seed=4671)
gcode = jobs["arc_pair"]
```

## Coverage

Times below are simulated milliseconds observed with the reference CoreXY, stock lab settings, 1 kHz sync and 100 ms of settling. Each job has its own start point in millimetres. Pass the same X and Y to `MechanicsConfig(origin_x_mm=..., origin_y_mm=...)` when modelling span compliance.

| Key | Start XY | G1 moves | Time (ms) | Excitation |
| --- | --- | ---: | ---: | --- |
| `mixed_chamfers` | 25, 30 | 13 | 419 | A closed outline combines acute and shallow bevels with a concave notch. |
| `unequal_shuttles` | 145, 145 | 7 | 386 | Four full reversals retrace unequal distances on a vertical axis and a 2 to 1 oblique line. |
| `arc_pair` | 75, 25 | 50 | 304 | Two tangent semicircles of different radii change curvature sign. Each has 24 chords shorter than 0.3 mm. |
| `chirped_raster` | 34, 120 | 14 | 382 | The pitch and lateral stroke shrink and reopen at constant requested feed. Actual frequency depends on planner limits. |
| `dwell_restarts` | 132, 60 | 6 | 398 | Pauses of 8, 22 and 54 ms separate unequal moves and permit partial or longer settling. |
| `diagonal_handoff` | 98, 155 | 7 | 372 | After sign acquisition, six diagonals alternate the moving belt with both directions represented. |
| `spiral` | 90, 90 | 53 | 453 | Two outward turns increase radius by a factor of four and continuously change tangent direction. |

## Reproducibility and checks

The generator creates a local random stream per integer seed and family name. Each stream varies uniform spatial scale by up to 6% and requested feed by up to 5%. Rounding the scale before rendering preserves exact diagonal handoffs and retraces on the five-decimal millimetre grid. The default corpus SHA-256 over the concatenated UTF-8 jobs in the order above is `c76f211f9f628c100622a5912e817dfc556e176507f5b19cc02e4b934aa8f344`.

Every batch job sets its simulated position at Z = 5 mm, waits 25 ms, uses absolute G1 motion within 180 × 180 mm and finishes with M400. A cardinal first stroke gives both A = X + Y and B = X − Y at least 2 mm of travel before a turn. The generator rejects duplicate names or relative paths, including copies changed only by translation, feed, dwell or subdivision. It checks templates before variation and serialized coordinates after rounding. The 0.5 s minimum-time check uses distance divided by requested speed plus dwells. Only a planner replay measures acceleration, shaping and settling delays.

Run the focused checks from the PrintSim checkout.

```sh
uv run pytest tests/test_firmware_challenges.py -q --tb=short
```

Geometry tests compare 100 seeds with earlier fixtures by relative path hash and verify turn sense, retraces, changing pitch, pauses, belt sharing and winding angle. With the paired Kalico checkout and simulator toolchain available, the seven stock tests use real Klippy batch motion, two host-compiled MCU processes, auto table sign, sampled drive, nonlinear mechanics, a shared supply and 8 kHz metrology. The tests require a completed run under 650 simulated ms per job, both signs learned, nonzero offsets and zero table underruns. Check the skip count if running without Kalico.

These synthetic XY tests exercise the digital loop under the stated models. They omit extrusion, homing and actual board timing. The jobs use simulated position assignment and belong only in the batch lab.

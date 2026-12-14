# Host feedforward experiments

The paired lab uses a frozen `ControlConfig` in `AdvancedConfig.control`.
Select a preset from `printsim.sil.firmware_control.CONTROL_PRESETS`.
Both `None` and `ControlConfig()` preserve the existing table and setup hashes.
The controller operates on continuous, shaped A/B plan samples. The step
packets, nominal XY reference, sync cadence and physical model stay fixed.

```python
from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
from printsim.schema.printer import PrinterSpec
from printsim.sil.firmware_advanced import AdvancedConfig
from printsim.sil.firmware_control import CONTROL_PRESETS
from printsim.sil.firmware_lab import run_firmware_lab

spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
advanced = AdvancedConfig.from_spec(
    spec, ff_polarity="auto", metrology=True, control=CONTROL_PRESETS["combined"]
)
result = run_firmware_lab(spec, advanced=advanced, cases=("nominal", "load_bias"))
```

## Presets and experimental scope

These sixteen settings are fixed before running the comparative campaign.
Values omitted from the table use the stock defaults.

| Preset | Plan sample shift | Prediction horizon | Current and slew weights | Other settings |
| --- | --- | --- | --- | --- |
| stock | 0 | off | inactive | Equal sharing |
| preview | +0.15 ms | off | inactive | Earlier application of planned changes |
| coupled | 0 | off | inactive | Mode gain 0.25, position gain 0.35, frequency coefficient −0.001/°C |
| predictive | 0 | 6 ticks | 0.06, 0.03 | Velocity prediction |
| combined | −0.40 ms | 8 ticks | 0.05, 0.08 | Same scheduling as coupled |
| span | 0 | off | inactive | Move halfway from equal to span-weighted sharing |
| tracking | 0 | 16-tick position response | Unit velocity-change penalty | Correct 40% of the normal path offset and 10% of the tangential offset |
| friction | 0 | 16-tick position response | Unit velocity-change penalty | Correct 44% of the normal path offset and 8% of the tangential offset, with uncertain drag |
| adaptive_drag | 0 | 16-tick position response | Unit velocity-change penalty | Interpolate the tracking velocity from delayed motor feedback |
| accel_drag | 0 | 16-tick position response | Unit velocity-change penalty | Use compliant belt dynamics and a payload uncertainty check during acceleration |
| transition_drag | 0 | 16-tick position response | Unit velocity-change penalty | Withdraw a contradicted drag correction faster |
| variable_drag | 0 | 16-tick position response | Unit velocity-change penalty | Scale return rate by estimated load change |
| planned_drag | 0 | 16-tick position response | Unit velocity-change penalty | Discount withdrawal near turns and stops |
| preview_drag | 0 | 16-tick joint response | 0.60 amplitude, 0.40 slew | Four position substeps, joint belt constraints and rapid withdrawal |
| contour_drag | 0 | 16-tick joint response | 0.06, 0.03 | 0.30 normal / 0.0 tangent, 0.18 turn floor, ±5 ms turn window, 19 ms startup, joint motion preview and rapid withdrawal |
| combined_drag | 0 | 16-tick joint response | 0.60 amplitude, 0.40 slew | Joint predictor with variable, planned withdrawal |

The default short motion was used for nominal exploration. In particular,
the delay in `combined` was chosen to test whether some of the contour
overshoot induced by preview could be removed at the expense of greater
time-aligned error. Initial testing showed sensitivity to the startup sign
policy. The default motion is therefore development data. For an independent
test, freeze the controller and gains first, then replay unseen geometries,
loads and seeds against their own stock controls. Inspect each case's current,
voltage, contour and settling constraints alongside the cost.

## Table construction

The time shift changes the time at which the host samples the shaped plan.
A positive shift reads ahead. Knot timestamps stay on their original integer
tick grid. Kalico's `FFTableGenerator` computes the signed velocity and
torque with its Kelvin–Voigt inverse, rail friction and recoil model. The
same host helper calculates the per-motor torque reserve after the PID
limit and field weakening. The predictor never rewrites torque words.

* Mode coupling uses Kalico's `CoreXYModeSpaceCoupling` at the absolute
  shaped Cartesian position. All spatial callbacks add back the start XY.
* Frequency scheduling uses the ratio of local to center frequency in
  each available FEA grid. Without a grid, each belt's two parallel spans
  give a center-normalized stiffness of `1 / (4 w_front w_rear)`. The square
  root of the mean over the two belts gives an approximate frequency ratio.
  The scheduled locked-rotor frequency multiplies its nominal value by
  `(1 + position_gain (ratio − 1)) (1 + coefficient (ambient_c − 25))`,
  clamped to 0.85–1.15. Ambient temperature is a proxy for belt temperature.
  The coefficient and the parallel-span fallback are hypotheses for testing.
* Span sharing uses Kalico's `AWDSpanWeighting`. The rear leader and front
  follower each get their own generator. The load and friction multipliers
  are `1 + span_gain (2 w − 1)` and sum to two before quantization and
  saturation. Rotor inertia remains local. The union of the two timestamp
  sets supplies paired knots, filling single-stream idle positions with
  explicit zeros and retaining joint idle gaps. The two tables are sent
  to separate MCU motor queues.

## Finite-horizon velocity estimate

With angular bandwidth `ω = 2π f_velocity`, tick duration `T`, decay
`a = exp(−ω T)` and host speed `r` in rpm, define

```text
d[k] = (r[k+1] − r[k−1]) / (2 ω T)
y[k] = (r[k+1] + r[k]) / 2
v[k+1] = a v[k] + (1 − a) (u[k] + d[k])
```

This reduced rotor model assumes the planned load is compensated and
uses the central difference as the expected inertial feedforward.
The speed-to-current gain `K` in A/rpm is the rotor velocity-loop gain
used in the plant. The controller minimizes the following sum over
the horizon, using the signed planned q current `I` in amperes.

```text
(v[k+1] − y[k])²
  + current_penalty (R_initial / R_25) (u[k] − v[k] + I[k] / K)²
  + slew_penalty (u[k] − u[k−1])²
```

The first command follows from a small linear least-squares solve with
fixed coefficients. The host rounds this command and limits its change
to 20% of the signed velocity magnitude and the unused q-axis reserve
divided by `K`. It also applies the fixture's 2,000 rpm cap. This preserves
zero and sign at each knot. The projected command advances the predictor
for the next solve. Sparse gaps restart the estimate from rest.

This is a preview controller with a projected first move. It uses no future
plant measurements. It approximates the velocity loop and does not model
the full d/q dynamics or packet latency in its prediction. The current
penalty is a proxy. The compiled sign guard, saturation, queue checks and
physical replay remain necessary. A stationary belt can have a torque plan
without enough target changes to learn an automatic polarity.

## Tracking-aware position preview

`CONTROL_PRESETS["tracking"]` uses a frozen `TrackingConfig`. This subclass
adds fields only to the new preset, keeping earlier controller manifests
and table hashes stable. It starts from the stock host tables. The inputs
are the planned shaped belt coordinates, nominal XY, signed table knots,
nominal machine parameters and sync period. There is no replay feedback.

The host predicts nozzle motion separately along X and Y. Each axis has
a reflected rotor mass `M = 4 J / r²`, load mass `m`, spring `k = m ω_b²`
and damper `c = 2 ζ m ω_b`. With rotor position `p`, nozzle position `x`,
drive acceleration `a`, filtered rotor velocity `v` and belt force `F`,
the six-state approximation is

```text
F = k (p − x) + c (p′ − x′)
M p″ = M a − F
m x″ = F − F_rail tanh(shaped_speed / v₀)
a′ = 2π (1200 Hz) [ω_v (u − ω_p p − v) − a]
v′ = (p′ − v) / (160 µs)
```

Here `u` adds the position-loop term `ω_p shaped_position`, planned FF
velocity and equivalent velocity from the signed FF torque. The predictor
averages adjacent knots and uses 16 implicit midpoint substeps per tick.
It omits nonlinear belt motion, sensor noise, transport and voltage limits.
The simulator continues to test the resulting commands against those
effects when enabled.

The position goal starts on the shaped path. The vector to the nominal
path at the same instant is split along and across the local tangent.
Weighting the normal component more heavily aims to preserve corner
geometry without introducing a uniform delay. At rest the entire offset
uses the normal weight. The predicted position error divided by tick
duration gives a speed residual `e`. For a 16-tick impulse response with
midpoint interpolation, the convolution operator `G` maps velocity changes
to this same scale. The host takes eight gradient steps from zero toward
the minimum of `‖G d − e‖² + ‖d‖²`. Its step for the half-gradient is
`1 / (1 + ‖g‖₁²)` for impulse kernel `g`. This is an offline batch solve.
Repeated adjoint convolutions can use more than 16 ticks of planned data.

Transform the correction back into A/B and apply gain 1.25. Keep the
first 10 ms of each belt's table unchanged and ramp in over the next
4 ms. Project each correction into the smaller of 15% of the knot speed
and the unused q-current reserve converted to speed. The fixture cap is
2,000 rpm. Signs, zeros, sparse timestamps and torque remain under the
existing guard and headroom rules. Automatic polarity can still take
longer than the startup ramp.

Only the default square and `thin_wall` training fixtures informed these
settings. In the nominal sampled-drive development replay with automatic
polarity, tracking reduced square RMS error from 33.59 µm for `combined`
to 29.75 µm while peak contour changed from 60.36 to 60.19 µm. On the
thin wall, RMS error fell from 20.32 to 18.43 µm but peak contour rose
from 52.83 to 54.32 µm. The wall's simulated print error exceeded stock
by 0.086 percentage point. These training comparisons do not establish
an improvement on independent motion.

## Rail friction and reversals

The `friction` preset retains the tracking model, projection and startup
window. The original estimate evaluates drag at the shaped command speed.
That speed can cross zero before the physical carriage reverses. The new
estimate also propagates three independent carriage states with drag limits
of 0.70, 1.00 and 1.30 times nominal. This ±30% sensitivity band matches
the rail-force range in `firmware_lab._stress_cases`. It represents
uncertainty in friction coefficient and preload in the Coulomb model.
It is an experimental range without a measured probability distribution.

For each state the discrete model gives a friction-free midpoint speed
`v_free` and the speed reduction per newton `c`. Bisection solves
`F = F_limit tanh((v_free − c F) / v₀)` with the signed force subtracted
from the drive. At rest this gives zero force. Near zero speed the slope
is `F_limit / (v₀ + c F_limit)`. The force opposes predicted motion even
through sign changes.

The inverse uses 50% of the original drag prediction and 30%, 10% and
10% of the low, nominal and high drag predictions respectively. This
weighted squared-error objective gives lower-drag overcompensation more
weight. Only the captured plan and nominal inputs enter table generation.
The same knots serve all subsequent rail perturbations.

The development fixtures were the square and `thin_wall` with automatic
polarity. At 0.70× drag, RMS tracking error fell from 29.545 to 29.517 µm
and from 18.420 to 18.284 µm respectively. Square peak contour error
fell from 57.065 to 56.822 µm and the wall peak stayed at 54.257 µm.
Wall RMS contour rose slightly from 5.370 to 5.383 µm. At 1.30× drag,
RMS tracking error rose from 30.242 to 30.360 µm and from 19.324 to
19.669 µm. These are training trade-offs. The preset does not guarantee
lower error across the envelope.

## Estimating drag during acceleration

`accel_drag` uses the [same sensors and velocity tables](#adaptive-rail-drag) as `adaptive_drag`. Only the Kalico force estimator changes. A corner may provide data on one axis while the other reverses. Neither estimator receives the selected payload, true rail force, switch time or true toolhead coordinates.

For one Cartesian projection let `F` be motor force, `y` shaft travel, `R = 4J/r²` reflected rotor mass, `m` moving mass and `ω² = k/m` the squared locked-rotor angular frequency. The belt transmits `B = F − R y″`. Approximate the load position by `x ≈ y − B/k`. The force opposing travel is then

```text
D = B − m x″ ≈ F − (R+m) y″ + B″/ω²
```

This approximation drops the viscous part of belt stretch. Directly differencing the quantized encoder four times would magnify noise. Instead, `AccelDragEstimator._kernel` in Kalico transfers the second derivative on B to a Gaussian weight with σ = 4 ms. Every 3 ms it uses 31 interior boundaries across the last 32 complete 1 ms intervals. The curvature weights sum to zero. The force weights account for the 20 µs offset of left-edge ADC samples and the different second moments of paired current bins and the acceleration stencil. Encoder velocity in mm/s divided by milliseconds gives m/s².

Divide each weighted force by the weighted mean of `tanh(v/knee)`. Ignore projections with direction magnitude below 0.90 or mean speed magnitude below 28 mm/s. Keep estimates from 50% to 150% of nominal. Average qualifying axes once per window. A dynamic window has at least one qualifying axis with absolute weighted acceleration of at least 1 m/s². Counts include overlapping windows.

Use up to nine observations younger than 90 ms. Require four with median absolute deviation at most 10% of nominal. The median can become visible from tick 44. Apply a 7% deadband. For each observation subtract a payload uncertainty allowance of `0.10 m |mean acceleration / direction|` from the deviation projected along the median change. The median remaining margin must exceed 3% of nominal to move the target away from unity. This heuristic uses shaft acceleration as a proxy for load acceleration. A consistent estimate can still reflect inertia. The dashboard reports the number of ticks this test vetoed. The table scale slews by at most 0.01 per ms within 0.70–1.30. Invalid sensor frames clear history and reset the scale immediately.

In the [acceleration campaign](firmware_research.md#acceleration-and-payload-campaign), compare false interventions on the nominal and payload cases, usable estimates on new paths, and motion error separately. The analytic tests in Kalico's `test/test_tmc4671_rail_drag.py` include sinusoidal motion at finite stiffness and constant acceleration with a mass mismatch. PrintSim's `tests/test_firmware_adaptive_drag.py` exercises the compiled boards across a hidden load change.

### Withdrawal rule

In `klippy/extras/tmc4671_rail_drag.py`, `TransitionDragEstimator` inherits the acceleration-aware force balance and payload check. The only shortcut removes an existing correction. Require an active scale outside the 7% deadband and three accepted projections at consecutive 3 ms boundaries. In each, the residual in the current correction direction must be at most 7% of nominal and disagree with the active setting by more than 15% of nominal after subtracting payload uncertainty. The newest observation may rebound toward the old setting by at most 4% of nominal.

Overlapping windows can amplify one ADC error. For each Cartesian force channel, compare bins with the median of their three preceding and three following neighbors in the 32 ms history. A deviation exceeding both twice the nominal drag and three times the neighbors' range vetoes the fast path. This check leaves the raw measurements untouched.

Once triggered, discard older evidence except the latest two windows. Reduce the active correction toward unity by at most 0.04 per ms. Hold unity for a full tick before applying any new correction. The usual four-window agreement test, payload veto, 0.01 per ms application rate and 0.70–1.30 bounds still apply. Invalid feedback clears the history immediately. The replay summary includes `withdrawals` and `last_withdrawal_ms`, the latest detection time including feedback delay. Neither the true force nor the switch schedule is an estimator input.

### Joint belt preview

`preview_drag` predicts a six-state rotor, belt and drive response per Cartesian axis. Four substeps per sync period resolve changes in the shaped position demand. Feedforward stays fixed at the midpoint value during those substeps. The predictor solves for opposing rail force at each substep and freezes that force for the incremental 16-tick response. The continuous shaped trajectory approximates the discrete step train.

Let G map velocity corrections to position error divided by the sync interval. The new solver takes 24 projected gradient steps minimizing ||Gδ − e||² + 0.60 ||δ||² + 0.40 ||Dδ||², with D the first difference. It projects each XY update onto the available velocity range in A = X + Y and B = X − Y, then transforms back to XY. Each belt has its own headroom from the existing torque word and a 15% speed cap. An omitted knot has zero allowance. Integer rounding, startup ramp, sign, torque and timestamp rules still apply at output. The preview preset also changes normal and tangential path shares to 0.25 and 0 and the correction gain to 1. Treat improvements as a joint effect of the solver and gains.

### Contour-constrained goal

Let s be shaped XY, p nominal XY, t the unit tangent of s and h = ((p − s) · t)t. The orthogonal gap is n = p − s − h. The old preview goal is s + 0.25 n. If the nozzle reverses along a straight line then n can be zero even when the nozzle falls well short of the tip.

For `contour_drag`, form unit chords from p at −5 ms to the current knot and from the current knot to +5 ms, clipping the indices at the ends. Call their dot product c. A stationary chord contributes a zero vector, giving the partial weight of a right angle. The turn weight w = clip((0.35 − c) / 1.10, 0, 1) vanishes on straights and saturates for c ≤ −0.75. Project the desired along-path share onto the interval [0.18 w, 1]. The resulting target is

    s + 0.30 n + max(tangent_share, 0.18 w) h

The preset uses zero base tangent share. At zero shaped speed h vanishes. Away from the stop, reversing t preserves h. Only nominal and shaped XY enter the calculation. Both the continuous solver and the integer output retain the first 19 ms of each table, then output ramps over 4 ms. The same calculation applies to all three precomputed drag banks. This is a constraint on the predictor goal. Quantization, belt limits and model mismatch can still leave a larger measured contour error. The [paired contour study](firmware_research.md#contour-constrained-preview) checks both directions of the error independently of the predictor.

### Variable withdrawal and motion support

For a qualified contradiction, the Kalico observer computes the signed difference between the active correction and each of the last three measured drag ratios, less its payload uncertainty. A smoothstep on the median minus median absolute deviation across 0.30 to 0.50 gives strength s. Without enough evidence, ordinary estimation and the 0.01 per tick limit continue. Positive strength permits a rate of 0.01 + 0.03 s toward neutral. Withdrawal still visits neutral before learning a new setting.

The planned variant scales s by evidence of continuing motion. It samples 4 ms velocities over a 40 ms window starting 10 ms after feedback delivery. It discounts intervals below 35 mm/s, short remaining motion, changes of direction and peak accelerations between 10 and 50 m/s². A missing tail counts as stopped. Only nominal XY from the frozen plan enters this forecast. The true load, switch time and realized future trajectory are unavailable. Veto counts measure rejected opportunities, which can repeat during one transition.

### Pressure schedule

`pressure-e-v1` keeps a separate forward estimate of filament compression. On each eligible interval it estimates demand from the most recent completed shaped XY displacement and the source E per mm. A modeled outflow deficit can advance filament, with gain reduced by existing pressure advance. The algorithm limits feed changes to 30%, advances at most 8% of a segment, reserves enough remaining feed to repay the advance, and respects the configured flow ceiling. A source already above the ceiling keeps its original schedule. Pulls, primes, mixed debt repayment and travel keep their original timing. The predictor receives no measured bead or future nozzle motion. The pressure model is shared with scoring, so a simulation improvement needs independent material evidence before physical use.

## Adaptive rail drag

The `adaptive_drag` preset uses the same 40% normal and 10% tangential correction as `tracking`. The paired Kalico host supplies the pure Python estimator in `klippy/extras/tmc4671_rail_drag.py`. It does not register commands, touch SPI or enable a printer feature. The telemetry path is experimental and simulated. It assumes four time-aligned encoder words, four averaged current measurements and a fixed two-tick return delay. A real implementation would need a measured telemetry rate, calibrated currents, synchronized clocks, latency bounds and a separate firmware review.

### Measurements and force balance

At each 1 ms boundary PrintSim latches four encoder positions and the average of the preceding 25 measured q-axis ADC samples per motor. It transmits neither true nozzle coordinates nor the plant parameters selected for that case. For signed motor currents in amperes let `A = I_A1 + I_A2` and `B = I_B1 + I_B2`. Virtual work for the CoreXY layout gives `F_x = Kt (A+B)/r` and `F_y = Kt (A−B)/r` in newtons. Apply the same sum and difference to the four encoder displacements, then divide by four to obtain Cartesian increments. The encoder differences wrap at 32 bits and use 65,536 counts per revolution.

Every 6 ms, inspect the preceding 24 complete intervals. An axis qualifies when its six 4 ms mean speeds stay within 8 mm/s of each other and all have magnitude at least 35 mm/s. Compute acceleration from the difference between the last and first 12 ms mean speeds divided by 12 ms. The matching triangular mean of the measured forces has weight `(min(i,23−i)+0.5)/144` in interval `i=0…23`. Subtract the inertial force using the nominal carriage mass plus four reflected rotor masses `4J/r²`. Project along the direction of travel. Reject results outside 50–150% of nominal. This estimates a shared, effective Coulomb force during steady motion. Inertia error, cable loads, ADC bias and belt dynamics can all resemble friction.

Average the valid axes for each window and keep at most nine such observations younger than 180 ms. Require at least three and a median absolute deviation no larger than 10% of the nominal force. The median drives a scale with a 4% deadband, 0.70–1.30 bounds and at most 0.01 change per millisecond. Insufficient evidence returns the target to 1. Missing or invalid measurement frames discard the history immediately. In replay the first encoder reading establishes the origin. With uninterrupted valid travel the earliest possible estimate arrives at tick 44.

### Causal application

Before generating any plant variants, PrintSim computes three `tracking` tables on the same nominal plan at 70%, 100% and 130% assumed drag. Only velocity may differ. Kalico receives integer velocities interpolated between the center and one endpoint at submission time. The original timestamp, torque word, startup gate, polarity learning, signed velocity clamp and ISR remain in force. No queued knot is rewritten. The 2 ms feedback delay excludes host lookahead. During streaming, timestamps normally lead the send boundary by 11 ticks, giving about 13 ms from the latest observed interval to a knot's timestamp. Transport and firmware interpolation still apply.

The replay key includes the source hashes, nominal calibration, delay and endpoint table hashes. The full recording retains the encoder words, interval currents, estimate and scale. The observer summary records the **last accepted** estimate, which may have expired by the end. Use `drag_estimate_n` at the time in question. Null means no current estimate. `drag_scale` is the rate-limited input to future submissions, including the return to nominal. A change in scale need not change an integer knot. The digest of submitted velocity commands includes board, submission tick and knot clock.

See the [paired campaign](firmware_research.md#adaptive-drag-campaign). The Kalico analytical tests and `tests/test_firmware_adaptive_drag.py` cover force recovery, clock and sensor failures, causality across a hidden drag step and fault handling during active correction.

## Audit

Nonstock settings are recorded in `setup.control`. The leader digest is
`setup.table_sha256` and a separate `setup.follower_table_sha256` identifies
a dual stream. Each board's `follower_table` reports the second set of
counters. The simulation issues no live printer configuration commands.
Run `pytest -q tests/test_firmware_control.py tests/test_firmware_dual.py tests/test_firmware_tracking.py tests/test_firmware_friction.py`
with the companion Kalico checkout to include the compiled replays.

# Sampled current control and encoder fault experiments

`DriveConfig` selects the [sampled four-motor controller](../../src/printsim/sil/firmware_drive.py) through the advanced firmware lab. Omitting it preserves the continuous approximation in `DQCoreXYFeedback`. Kalico supplies position targets and signed feedforward words. PrintSim models the encoder, current measurements, velocity estimate, current PI and averaged voltage applied to the winding equations. These calculations are a synthetic controller model. They do not emulate the internal fixed-point implementation of a particular drive IC.

## Event ordering

There are four controllers in A leader, A follower, B leader, B follower order. One PWM period is $T_s=40\,\mu\text{s}$ or 25 kHz. The MCU clock must contain an integer number of ticks per period. All four controllers use the same clock.

At a sample boundary the preceding interval is complete. The next sample runs when time advances beyond that boundary, after any target and offset writes at the same clock. The first sample is at clock zero. Repeated reads or advances to an unchanged clock consume no controller samples and draw no noise. An unrelated SPI transaction can split the physical integration step without updating the PI state. A torque or flux pulse entirely between PWM samples has no effect on the applied command or the sampled demand limits.

## Encoder and velocity

Let $s$ be physical shaft travel at pitch radius $r$ and $j$ the motor index starting at zero. The calibrated encoder error is

$$ e_j=E\,[\sin(s/r+j\pi/2)-\sin(j\pi/2)]. $$

The model quantizes $s+e_j$ first at encoder resolution and then at 65,536 position counts per turn. Let $n$ be that unwrapped position and $C$ the number of position counts per meter. The velocity estimate is

$$ \hat v_k=\hat v_{k-1}+\alpha\left(\frac{n_k-n_{k-1}}{C T_s}-\hat v_{k-1}\right),\qquad
\alpha=1-\exp(-T_s/\tau_v). $$

The first observation establishes position with zero estimated speed. A configured dropout freezes **one encoder** at its previous PWM reading, initially zero. The winding and rotor keep evolving. The start and end times in milliseconds are rounded to MCU ticks. The start is included and the end is excluded. During a dropout the velocity estimate decays. When feedback returns the accumulated displacement is observed in one sample, so a brief speed spike is possible. `encoder_drops` counts affected PWM samples. This experiment does not model a disconnected motor, missing step pulse or USB interruption.

## Current sampling and PI

The measured electrical phase error is

$$ \varepsilon=\frac{p}{r}(n/C-s)+(-1)^j\phi, $$

where $p$ is the pole-pair count and $\phi$ is the signed calibration error in radians. The controller observes true d/q currents rotated by $-\varepsilon$. Each d/q measurement gets a fixed signed bias, uniform noise with the configured RMS amplitude and rounding to the ADC increment. Bias signs alternate across motors and are opposite for d and q on a given motor. One seeded pseudorandom sequence serves the four motors in index order. The error model applies to d/q measurements directly. It omits analog filtering, clipping and individual phase sensor dynamics.

The existing proportional position and velocity cascade uses the measured position and filtered speed. The controller clamps the feedback request before adding the torque word and applying the d/q vector limit. For measured currents $d,q$, desired-minus-measured errors $e_d,e_q$, phase inductance $L$ and winding resistance $R$, the voltage equations are

$$
\begin{aligned}
b &= Lp\hat v/r,\qquad K_p=2\pi f_c L,\qquad K_i=2\pi f_c R,\\
v_d &= z_d+K_p e_d-b q,\\
v_q &= z_q+K_p e_q+b d+K_t\hat v/r.
\end{aligned}
$$

Here $f_c$ is the selected current bandwidth. Both integrators start at zero. Their update is $z_{k+1}=z_k+T_s K_i e$. When the voltage vector exceeds available headroom and $v_d e_d+v_q e_q>0$, the controller holds both integrators to avoid driving further into saturation. `antiwindup_ticks` counts these motor-sample events.

The command rotates by $+\varepsilon$ to recover the true rotor basis at sampling. The commanded **stator voltage vector** then stays fixed until the next sample. For each winding substep of length $h$ the model projects it back into the moving rotor basis using the negative of the predicted angular displacement

$$ \Delta\theta=\frac{p}{r}\left(s_{start}-s_{sample}+\tfrac12 h v_{start}\right). $$

This midpoint projection uses already available mechanical state. The winding solver reapplies the voltage limit at every physical substep, including when a shared supply sags. Below saturation the model holds requested voltage magnitude. Real switch duty, dead time, switching losses and ripple are outside this approximation. Shorter integration steps refine the midpoint projection without changing the PWM rate.

## Reading a replay

| Signal | Meaning |
|---|---|
| `adc_q_a`, `adc_d_a` | Last sampled currents in the estimated electrical frame, also used for simulated current telemetry |
| `current_a`, `id_a` | Instantaneous winding state in the true electrical frame |
| `estimated_mm_s` | Filtered shaft velocity |
| `phase_error_deg`, `peak_phase_error_deg` | Signed sampled error and maximum absolute error, unwrapped to expose lost turns |
| `peak_encoder_displacement_um` | Maximum absolute difference between reported and actual shaft position at PWM samples |
| `peak_adc_error_ma` | Largest ADC offset, noise and quantization error relative to the rotated currents |
| `pwm_updates` | Number of shared four-motor sample instants |

A board read at an exact PWM boundary can observe live encoder counts with the previous sampled current. Compare these signals on their own timebases. Large rotor accelerations or long dropouts can make the frozen-speed projection or unfiltered reacquisition spike significant. Repeat such studies at finer plant steps and inspect the voltage, current and work balances. No measured hardware calibration is implied by the defaults.

[Focused tests](../../tests/test_firmware_drive.py) cover tied writes, split integration intervals, quadrature resolution, the half-open dropout interval, current PI response, stator voltage projection, measured register values, repeatability and whole-plant energy balances.

# Nonlinear drive mechanics in the paired firmware lab

Pass `mechanics=MechanicsConfig(...)` to `DQCoreXYFeedback` to study how the four rotors share load. Omitting it preserves the original linear span solver. All drives see the same simulated carriage and frame. An electrical command affects future encoder positions through the rotor equations. The simulation requires no physical printer.

This is a reduced sensitivity model. Its settings are synthetic. Compare runs with identical captured motion, timing, electrical settings and initial pose. A result from one set of coefficients cannot establish a hardware limit.

## Coordinates and compliance

Let $s_i$ be rotor displacement at the nominal pulley radius $r$. Once per revolution, eccentricity introduces a signed displacement

$$ u_i=s_i+\epsilon_i\rho\sin(s_i/r),\qquad \epsilon=(1,-1,1,1). $$

The phase convention is A leader, A follower, B leader, B follower. Encoders measure the rotor coordinate. Belt forces act through the derivative of $u_i$, so a pulley displacement error also changes the reaction torque. The solver uses the secant derivative over each interval.

On axis $a$, the carriage coordinate relative to the drive supports is $z_a=q_a-f_a$. Here $q$ is the nozzle position and $f$ the projected frame displacement. For each end $i$ in $\{0,1\}$, extension in the projected span is

$$ e_{ai}=\tfrac12(u_{Ai}+\sigma_a u_{Bi})-z_a,\qquad \sigma_X=1,\quad \sigma_Y=-1. $$

The two support modes, their modal masses and the compliance allocation are those of [FlexibleFrame](../../src/printsim/sil/flexible_frame.py). For a locked-rotor stiffness $K_L$ and frame compliance share $b$, the combined span stiffness is $K_b=K_L/(1-b)$. The support stiffness is $K_L/b$ if $b>0$. A zero share fixes that support. This avoids counting the same frame compliance twice.

Let $H$ be half the axis travel, $L_f$ the fixed span from the plant and $x$ the relative carriage coordinate plus the capture origin, measured from bed center and clamped to $[-H,H]$. The dimensionless span length is

$$ \ell_i=1+(-1)^i\,g\,x/(H+L_f). $$

The origin defaults to (50, 50) mm. Set it to the actual capture start. Travel limits only bound the length calculation. They do not impose hard stops. The center stiffness for each end is

$$ K_i=\tfrac12 K_b (1+(-1)^i a) (T/T_r)^p. $$

Here $g$ is `span_gain`, $a$ is `end_imbalance`, $T$ is pretension and $p$ is `tension_exponent`. The reference $T_r=65$ N and exponent default of 0.25 follow [NonlinearBeltConfig](../../src/printsim/sil/nonlinear_belt.py). The drive can also apply independent signed shaft load biases through the existing `load_bias_a` inputs.

## Backlash, tension and relaxation

A total clearance of `backlash_um` gives a half-gap $b_g$. With $x=|e|-b_g$, engaged extension $d$ is zero for $x\le0$, has magnitude $x^2/(2b_g)$ for $0<x<b_g$, then magnitude $x-b_g/2$. It carries the sign of $e$. Zero clearance gives $d=e$. This smooth transition allows a reversal to disengage and re-engage without a jump in stored energy.

With relaxation share $\lambda$, use $k=(1-\lambda)K_i$ and $k_c=\lambda K_i$. Define $w=d/\ell$, $w_s=2T/k$, $B=p[k/(4T_r)]^2$ and $[u]_+=\max(0,u)$. The stored energy above balanced preload is

$$ U=k\ell F(w)+\tfrac12 k_c(d-c)^2,\qquad
F(w)=\tfrac12 w^2-\tfrac14 [|w|-w_s]_+^2 + \tfrac14 B w^4. $$

The elastic tensions on the opposing paths are $[T-k|w|/2]_+$ and $T+k|w|/2+kB|w|^3$. Once a path unloads it cannot push. The tangent stiffness drops by half the linear term at slack onset. The quartic term is a synthetic hardening law. These are equivalent elastic tensions. The dashpot and Maxwell forces are reported through their dissipated work, separately from the elastic tension estimates.

The internal coordinate $c$ follows $\tau\dot c=d-c$. This Maxwell branch relaxes at fixed displacement and generates a hysteresis loop on reversal. Its deformation is recoverable. A parallel viscous coefficient $C_i$ scales with the square root of the center stiffness multiplier and with `damping_scale`. Both losses are nonnegative,

$$ P_{loss}=C_i\dot d^2+k_c\tau\dot c^2. $$

## Discrete work and observables

The midpoint solve uses the held drive input and the current mechanical state. It iterates over four shaft and two relative carriage velocities with the support reactions eliminated. The Maxwell update is $\Delta c/h=(\bar d-c_0)/(\tau+h/2)$ for interval duration $h$. For the main spring the exact discrete work identity is

$$ \Delta(k\ell F)=k\left[ G\,\Delta d+(\bar F-\bar w G)\,\Delta\ell\right],\qquad G=\Delta F/\Delta w. $$

Bars denote endpoint averages. The derivative supplies the coincident endpoint limit. The second term contributes to the carriage reaction. Changing stiffness as the carriage travels without this term would introduce or remove unaccounted energy. The solver applies the same discrete chain rule to engagement and pulley displacement.

`mechanics_residual_j` measures span storage change plus span losses minus work at the span inputs. The existing whole-plant mechanical balance independently includes rotor, carriage and frame kinetic energy, support elasticity, rail drag, modal damping, shaft load work and electromagnetic work. The electrical, thermal and optional DC-link energy checks remain active.

| Output | Interpretation |
|---|---|
| `tension_n`, `tight_tension_n` | Weak and strong elastic tensions in X0, X1, Y0, Y1 order |
| `stretch_mm`, `creep_um` | Signed extension before engagement and internal Maxwell extension in the same order |
| `runout_um` | Signed pulley error in A0, A1, B0, B1 order |
| `slack_ticks` | Count of unloaded span pairs across integration substeps, up to four per step |
| `hysteresis_j`, `span_damping_j` | Cumulative Maxwell and viscous loss |

The solver stops on nonconvergence. Very stiff experimental combinations may require smaller `dt_plant_s`. Compare results under timestep refinement before attributing a difference to the mechanics. [Focused tests](../../tests/test_firmware_mechanics.py) cover the linear limit, independent virtual work derivatives, relaxation under balanced load, reversal, asymmetric loads and passivity.

## Limits of interpretation

The four projected spans do not resolve each individual idler path. Tooth jumps, permanent belt set, distributed waves, bearing clearance, gantry yaw and chassis torsion are outside this model. The two structural coordinates use projected modal participation from the plant. An absent mode stays absent. Temperature-dependent material properties, identified pulley phases and measured span maps would need separate calibration. Use the defaults for sensitivity studies and label changes to them.

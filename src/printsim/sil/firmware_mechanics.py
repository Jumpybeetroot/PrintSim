"""Passive span mechanics for the opt-in four-drive firmware experiment.

Each generalized span represents a pair of opposing tensile paths. Position
changes affect both elastic energy and the reaction on the carriage. See
docs/physics/firmware_mechanics.md for the force law and discretization.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from .nonlinear_belt import NonlinearBeltConfig

if TYPE_CHECKING:
    from .corexy_feedback import CoreXYFeedback
    from .flexible_frame import FlexibleFrame
    from .plant import PlantParams

_REFERENCE_N = NonlinearBeltConfig.pretension_n
_PHASE = (1, -1, 1, 1)  # A0, A1, B0, B1. A1 is half a turn out of phase.


@dataclass(frozen=True)
class MechanicsConfig:
    """Synthetic sensitivity settings. Positive end imbalance stiffens end 0."""

    origin_x_mm: float = 50.0
    origin_y_mm: float = 50.0
    pretension_n: float = _REFERENCE_N
    span_gain: float = 0.45
    tension_exponent: float = NonlinearBeltConfig.tension_stiffness_exponent
    end_imbalance: float = 0.025
    backlash_um: float = 1.5
    runout_um: float = 4.0
    creep_share: float = 0.035
    creep_tau_s: float = 0.025
    damping_scale: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(x) for x in asdict(self).values()):
            raise ValueError("Mechanics settings must be finite")
        if self.pretension_n <= 0 or self.creep_tau_s <= 0:
            raise ValueError("Pretension and creep time must be positive")
        if not (0 <= self.creep_share < 1 and 0 <= self.span_gain < 1 and abs(self.end_imbalance) < 1):
            raise ValueError("Invalid creep share, span gain or end imbalance")
        if (
            not 0 <= self.tension_exponent <= 1
            or min(self.backlash_um, self.runout_um, self.damping_scale) < 0
        ):
            raise ValueError("Invalid tension exponent, backlash, runout or damping")


class BeltMechanics:
    """Nonlinear replacement for the span forces in FlexibleFrame.

    X0, X1, Y0, Y1 are the four generalized spans. The same frame and
    velocities used by the linear solver remain visible to the observers.
    """

    def __init__(self, p: PlantParams, frame: FlexibleFrame, config: MechanicsConfig):
        self.config = c = config
        self.frame = frame
        self._radius = p.pulley_radius_m
        self._rho = c.runout_um * 1e-6
        if self._rho >= self._radius:
            raise ValueError("Pulley runout must be smaller than pulley radius")
        self._gap = 0.5e-6 * c.backlash_um
        self._half = (0.0005 * (p.x_max_mm - p.x_min_mm), 0.0005 * (p.y_max_mm - p.y_min_mm))
        self._offset = (
            0.001 * (c.origin_x_mm - p.x_min_mm) - self._half[0],
            0.001 * (c.origin_y_mm - p.y_min_mm) - self._half[1],
        )
        if (
            not all(math.isfinite(x) and x > 0 for x in self._half)
            or not math.isfinite(p.fixed_span_mm)
            or p.fixed_span_mm < 0
        ):
            raise ValueError("Expected finite workspace geometry and nonnegative fixed span")
        self._slope = tuple(c.span_gain / (x + 0.001 * p.fixed_span_mm) for x in self._half)
        ratios = (1 + c.end_imbalance, 1 - c.end_imbalance)
        factor = 0.5 * (c.pretension_n / _REFERENCE_N) ** c.tension_exponent
        total = [factor * ratio * k for k in frame.span_stiffness_n_m for ratio in ratios]
        self._k = [k * (1 - c.creep_share) for k in total]
        self._kc = [k * c.creep_share for k in total]
        self._threshold = [2 * c.pretension_n / k for k in self._k]
        self._hardening = [c.tension_exponent * (k / (4 * _REFERENCE_N)) ** 2 for k in self._k]
        self._c = [
            0.5 * c.damping_scale * d * math.sqrt(2 * factor * ratio)
            for d in frame.span_damping_ns_m
            for ratio in ratios
        ]
        self._creep = [0.0] * 4
        self._extension = [0.0] * 4
        self._runout = [0.0] * 4
        self._low = [c.pretension_n] * 4
        self._high = self._low[:]
        self.min_tension_n = self.peak_tension_n = c.pretension_n
        self.peak_stretch_mm = self.peak_creep_um = self.peak_runout_um = 0.0
        self.slack_ticks = 0
        self.hysteresis_j = self.viscous_j = 0.0
        self._work = self._stored = self._initial = 0.0

    def model_info(self) -> dict:
        return dict(
            **asdict(self.config),
            span_order=["X0", "X1", "Y0", "Y1"],
            pulley_phase_signs=list(_PHASE),
            spring_n_m=self._k[:],
            relaxation_spring_n_m=self._kc[:],
            damping_ns_m=self._c[:],
            position_slope_per_m=list(self._slope),
            reference_tension_n=_REFERENCE_N,
        )

    def metrics(self) -> dict:
        return dict(
            min_tension_n=self.min_tension_n,
            peak_tension_n=self.peak_tension_n,
            peak_stretch_mm=self.peak_stretch_mm,
            peak_creep_um=self.peak_creep_um,
            peak_runout_um=self.peak_runout_um,
            slack_ticks=self.slack_ticks,
            hysteresis_j=self.hysteresis_j,
            span_damping_j=self.viscous_j,
            mechanics_residual_j=self._stored
            - self._initial
            + self.hysteresis_j
            + self.viscous_j
            - self._work,
        )

    def sample_fields(self) -> dict:
        return dict(
            tension_n=self._low[:],
            tight_tension_n=self._high[:],
            stretch_mm=[x * 1e3 for x in self._extension],
            creep_um=[x * 1e6 for x in self._creep],
            runout_um=[x * 1e6 for x in self._runout],
        )

    def _engagement(self, e):
        # A flat backlash window with a C1 engagement ramp on each side.
        if not self._gap:
            return e, 1.0
        x = abs(e) - self._gap
        if x <= 0.0:
            return 0.0, 0.0
        if x < self._gap:
            return math.copysign(0.5 * x * x / self._gap, e), x / self._gap
        return math.copysign(x - 0.5 * self._gap, e), 1.0

    def _coordinate(self, axis, z):
        half = self._half[axis]
        return min(half, max(-half, z + self._offset[axis]))

    def _state(self, p):
        runout = [s * self._rho * math.sin(x / self._radius) for s, x in zip(_PHASE, p.pos)]
        u = [x + dr for x, dr in zip(p.pos, runout)]
        spans = []
        for a, sign in ((0, 1), (1, -1)):
            z = p.xy[a] - self.frame.frame_m[a]
            coord = self._coordinate(a, z)
            for i in (0, 1):
                j = 2 * a + i
                ell = 1.0 + (1 - 2 * i) * self._slope[a] * coord
                e = 0.5 * (u[i] + sign * u[i + 2]) - z
                d, slope = self._engagement(e)
                w = d / ell
                slack = max(0.0, abs(w) - self._threshold[j])
                spans.append((ell, e, d, slope, w, slack))
        return runout, spans

    def _energy(self, spans):
        total = 0.0
        for j, (ell, _, d, _, w, slack) in enumerate(spans):
            total += (
                self._k[j] * ell * (0.5 * w * w - 0.25 * slack * slack + 0.25 * self._hardening[j] * w**4)
            )
            total += 0.5 * self._kc[j] * (d - self._creep[j]) ** 2
        return total

    def mechanical_energy_j(self, p: CoreXYFeedback) -> float:
        frame = self.frame
        energy = 0.5 * p.rotor_mass_kg * sum(v * v for v in p.rotor_v) + self._energy(self._state(p)[1])
        for a in (0, 1):
            energy += 0.5 * p.axis_mass_kg[a] * p.xy_v[a] ** 2
            energy += 0.5 * frame.modal_mass_kg[a] * frame.frame_v_m_s[a] ** 2
            energy += 0.5 * frame.frame_stiffness_n_m[a] * frame.frame_m[a] ** 2
        return energy

    def step(self, p: CoreXYFeedback, h, drive, drag):
        """Solve end, rail and support velocities by simultaneous midpoint iteration."""
        frame = self.frame
        c = self.config
        half = 0.5 * h
        old_runout, old = self._state(p)
        if not p.substeps:
            self._initial = self._energy(old)
        # Eliminate each modal support. The rail velocity z' = q' - f'
        # has inverse impedance h/(2m_load) + inv_f.
        alpha = 1.0 / (1.0 + h * frame.modal_damping * frame._omega + half * half * frame._omega_sq)
        axes = []
        for a in (0, 1):
            free_f = alpha * (frame.frame_v_m_s[a] - half * frame._omega_sq * frame.frame_m[a])
            inv_f = alpha * half * frame._inverse_mass[a]
            impedance = 1.0 / (half / p.axis_mass_kg[a] + inv_f)
            z = p.xy[a] - frame.frame_m[a]
            axes.append((free_f, inv_f, impedance, p.xy_v[a] - free_f, z, self._coordinate(a, z)))
        rotor = p.rotor_mass_kg / half
        free = [(rotor * v + f) / (rotor + d) for v, f, d in zip(p.rotor_v, drive, drag)]
        inv = [1.0 / (rotor + d) for d in drag]
        decay = 1.0 / (c.creep_tau_s + half)
        speed = free[:]
        rail = [a[3] for a in axes]
        # The DQ plant holds substeps to at most 40 us. Fail explicitly
        # if an unusually stiff configuration does not converge.
        for iteration in range(48):
            u, jac, runout = [], [], []
            for i, v in enumerate(speed):
                angle = p.pos[i] / self._radius
                ds = h * v
                rho = _PHASE[i] * self._rho
                dr = rho * math.sin(angle + ds / self._radius)
                runout.append(dr)
                u.append(p.pos[i] + ds + dr)
                jac.append(
                    1.0
                    + (
                        (dr - old_runout[i]) / ds
                        if abs(ds) > 1e-13
                        else rho / self._radius * math.cos(angle)
                    )
                )
            forces, next_rail, updated = [], [], []
            for a, sign in ((0, 1), (1, -1)):
                _, _, imp, free_z, z, coord = axes[a]
                dz = h * rail[a]
                coord1 = self._coordinate(a, z + dz)
                coord_rate = (coord1 - coord) / dz if abs(dz) > 1e-13 else float(abs(coord) < self._half[a])
                load = 0.0
                for i in (0, 1):
                    j = 2 * a + i
                    length_slope = (1 - 2 * i) * self._slope[a]
                    ell = 1.0 + length_slope * coord1
                    e = 0.5 * (u[i] + sign * u[i + 2]) - (z + dz)
                    d, slope = self._engagement(e)
                    w = d / ell
                    slack = max(0.0, abs(w) - self._threshold[j])
                    _, e0, d0, slope0, w0, s0 = old[j]
                    # Discrete gradient of ell*F(w), d=ell*w:
                    # dU = k * [F'bar * dd + (Fbar-wbar*F'bar) * dell].
                    contact = (d - d0) / (e - e0) if abs(e - e0) > 1e-14 else slope0
                    ss = (slack - s0) / (w - w0) if w != w0 else math.copysign(float(slack > 0.0), w)
                    hard = self._hardening[j]
                    grad = (w + w0) * (0.5 + 0.25 * hard * (w * w + w0 * w0)) - 0.25 * (slack + s0) * ss
                    avg = 0.25 * (w * w + w0 * w0) + 0.125 * (
                        hard * (w**4 + w0**4) - slack * slack - s0 * s0
                    )
                    position_force = self._k[j] * (avg - 0.5 * (w + w0) * grad) * length_slope * coord_rate
                    rate = (0.5 * (d + d0) - self._creep[j]) * decay if self._kc[j] else 0.0
                    velocity = (d - d0) / h
                    viscous = self._c[j] * velocity
                    f = contact * (self._k[j] * grad + self._kc[j] * c.creep_tau_s * rate + viscous)
                    forces.append(f)
                    load += f - position_force
                    updated.append(((ell, e, d, slope, w, slack), rate, velocity, position_force))
                next_rail.append(p._load_speed(imp * free_z + load, imp))
            reaction = (
                forces[0] + forces[2],
                forces[1] + forces[3],
                forces[0] - forces[2],
                forces[1] - forces[3],
            )
            next_speed = [free[i] - 0.5 * inv[i] * jac[i] * reaction[i] for i in range(4)]
            change = max(abs(v - w) for v, w in zip(speed + rail, next_speed + next_rail))
            if change < 2e-11:
                break
            if iteration < 10:
                speed, rail = next_speed, next_rail
            else:
                speed = [0.5 * (x + y) for x, y in zip(speed, next_speed)]
                rail = [0.5 * (x + y) for x, y in zip(rail, next_rail)]
        else:
            raise ArithmeticError("Span midpoint solve did not converge, reduce dt_plant_s")
        loss = 0.0
        for a, zv in enumerate(next_rail):
            free_f, inv_f, imp, free_z, _, _ = axes[a]
            vf = free_f - inv_f * imp * (zv - free_z)
            qv = zv + vf
            frame.frame_m[a] += h * vf
            frame.frame_v_m_s[a] = 2.0 * vf - frame.frame_v_m_s[a]
            p.xy[a] += h * qv
            p.xy_v[a] = 2.0 * qv - p.xy_v[a]
            loss += frame.frame_damping_ns_m[a] * vf * vf + p._friction * zv * math.tanh(
                zv / p._friction_speed
            )
        frame.peak_frame_m = max(frame.peak_frame_m, math.hypot(*frame.frame_m))
        self._runout = runout
        self.peak_runout_um = max(self.peak_runout_um, 1e6 * max(map(abs, runout)))
        for j, (state, rate, velocity, position_force) in enumerate(updated):
            _, e, _, _, w, _ = state
            self._extension[j] = e
            self._creep[j] += h * rate
            self.peak_stretch_mm = max(self.peak_stretch_mm, abs(e) * 1e3)
            self.peak_creep_um = max(self.peak_creep_um, abs(self._creep[j]) * 1e6)
            self._low[j] = max(0.0, c.pretension_n - 0.5 * self._k[j] * abs(w))
            self._high[j] = c.pretension_n + self._k[j] * abs(w) * (0.5 + self._hardening[j] * w * w)
            self.min_tension_n = min(self.min_tension_n, self._low[j])
            self.peak_tension_n = max(self.peak_tension_n, self._high[j])
            self.slack_ticks += int(self._low[j] == 0.0)
            relaxation = self._kc[j] * c.creep_tau_s * rate * rate
            viscous = self._c[j] * velocity * velocity
            self.hysteresis_j += h * relaxation
            self.viscous_j += h * viscous
            loss += relaxation + viscous
            self._work += forces[j] * (e - old[j][1]) + position_force * h * rail[j // 2]
        self._stored = self._energy([s[0] for s in updated])
        p.dissipated_j += h * loss
        return tuple(next_speed)

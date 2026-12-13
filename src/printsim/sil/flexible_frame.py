"""Passive four-rotor CoreXY mechanics with two projected frame modes.

All generalized positions are in metres. For each axis, q is the nozzle in
the bed frame, f is the deflection of the drive supports, and u_i is the
position of one A/B motor pair projected onto that axis. The belt extensions
are u_i - (q - f). The load sees the two span forces minus rail friction.
The frame receives the opposite reaction plus its own restoring force.

The locked-rotor stiffness already contains structural compliance. Each
frame_mode_share allocates that fraction of the existing compliance to the
modal support. Its effective mass follows from the specified frame frequency.
This is a reduced model with independent X/Y projections of equal frequency.
It does not resolve a full FEA mode shape or chassis rotation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    from .corexy_feedback import CoreXYFeedback
    from .plant import PlantParams


def _rail_speeds(
    plant: CoreXYFeedback,
    xx: float,
    xy: float,
    yy: float,
    bx: float,
    by: float,
) -> tuple[float, float]:
    """Solve the symmetric 2x2 midpoint impedance with monotone rail drag."""
    if not xy:
        return plant._load_speed(bx, xx), plant._load_speed(by, yy)
    # Eliminate Y. The derivative in X is at least xx - xy^2/yy.
    ratio = xy / yy
    reduced = xx - ratio * xy
    rhs = bx - ratio * by
    friction = plant._friction
    if not friction:
        x = rhs / reduced
        return x, (by - xy * x) / yy

    # Each friction force is bounded by +/-friction. Bracket the true
    # solution around the frictionless one, then safeguard Newton steps.
    center = rhs / reduced
    width = friction * (1.0 + abs(ratio)) / reduced
    lower, upper = center - width, center + width
    x = plant._load_speed(rhs, reduced)
    v0 = plant._friction_speed
    slope = friction / v0
    for _ in range(64):
        y = plant._load_speed(by - xy * x, yy)
        sx = math.tanh(x / v0)
        residual = xx * x + xy * y + friction * sx - bx
        if abs(residual) <= 1e-14 * reduced * max(1.0, abs(x)):
            return x, y
        if residual > 0.0:
            upper = x
        else:
            lower = x
        sy = math.tanh(y / v0)
        derivative = xx + slope * (1.0 - sx * sx) - xy * xy / (yy + slope * (1.0 - sy * sy))
        candidate = x - residual / derivative
        x = candidate if lower < candidate < upper else 0.5 * (lower + upper)
    raise ArithmeticError("Coupled CoreXY rail friction solve did not converge")


class FlexibleFrame:
    """State for one CoreXYFeedback instance. Initialize at rest with the plant."""

    def __init__(self, params: PlantParams, *, enabled: bool = True):
        p = params
        shares = (p.frame_mode_share_x, p.frame_mode_share_y)
        if not all(math.isfinite(s) and 0.0 <= s < 1.0 for s in shares):
            raise ValueError("Frame compliance shares must be finite and in [0, 1)")
        if not all(math.isfinite(v) and v >= 0.0 for v in (p.frame_mode_freq_hz, p.frame_mode_damping)):
            raise ValueError("Frame frequency and damping must be finite and non-negative")
        self.requested = bool(enabled)
        self.enabled = bool(enabled and p.frame_mode_freq_hz and any(shares))
        self.share_xy = shares if self.enabled else (0.0, 0.0)
        self.frame_m = [0.0, 0.0]
        self.frame_v_m_s = [0.0, 0.0]
        self.peak_frame_m = 0.0
        self.modal_frequency_hz = p.frame_mode_freq_hz
        self.modal_damping = p.frame_mode_damping
        self._omega = math.tau * p.frame_mode_freq_hz
        self._omega_sq = self._omega * self._omega
        if not math.isfinite(self._omega_sq) or (self.enabled and not self._omega_sq):
            raise ValueError("Frame frequency outside the representable range")
        masses = (p.m_x_kg, p.m_y_kg)
        locked_hz = (
            p.f_x_hz if p.locked_rotor_x_hz is None else p.locked_rotor_x_hz,
            p.f_y_hz if p.locked_rotor_y_hz is None else p.locked_rotor_y_hz,
        )
        if not all(math.isfinite(v) and v > 0.0 for v in (*masses, *locked_hz)):
            raise ValueError("Expected positive finite axis masses and locked rotor frequencies")
        locked_k = tuple(m * (math.tau * hz) ** 2 for m, hz in zip(masses, locked_hz))
        # Kb and Cb are totals over both ends. Preserve the damping ratio
        # of the span subsystem when increasing its stiffness.
        self.span_stiffness_n_m = tuple(k / (1.0 - s) for k, s in zip(locked_k, self.share_xy))
        self.span_damping_ns_m = tuple(
            2.0 * z * math.sqrt(k * m)
            for k, m, z in zip(self.span_stiffness_n_m, masses, (p.zeta_x, p.zeta_y))
        )
        self.frame_stiffness_n_m = tuple(k / s if s else 0.0 for k, s in zip(locked_k, self.share_xy))
        self.modal_mass_kg = tuple(k / self._omega_sq if k else 0.0 for k in self.frame_stiffness_n_m)
        self.frame_damping_ns_m = tuple(
            2.0 * p.frame_mode_damping * self._omega * m for m in self.modal_mass_kg
        )
        coefficients = (
            *self.span_stiffness_n_m,
            *self.span_damping_ns_m,
            *self.frame_stiffness_n_m,
            *self.modal_mass_kg,
            *self.frame_damping_ns_m,
        )
        if not all(math.isfinite(v) and v >= 0.0 for v in coefficients):
            raise ValueError("Frame and span coefficients must be finite and non-negative")
        self._inverse_mass = tuple(1.0 / m if m else 0.0 for m in self.modal_mass_kg)

    def model_info(self) -> dict:
        """Report the effective compliance allocation and projected modal parameters."""
        return {
            "requested": self.requested,
            "enabled": self.enabled,
            "share_xy": self.share_xy,
            "modal_frequency_hz": self.modal_frequency_hz,
            "modal_damping": self.modal_damping,
            "modal_mass_kg": self.modal_mass_kg,
            "frame_stiffness_n_m": self.frame_stiffness_n_m,
            "frame_damping_ns_m": self.frame_damping_ns_m,
            "span_stiffness_n_m": self.span_stiffness_n_m,
            "span_damping_ns_m": self.span_damping_ns_m,
        }

    def mechanical_energy_j(self, plant: CoreXYFeedback) -> float:
        """Total kinetic and elastic energy after committing all four rotor updates."""
        energy = 0.5 * plant.rotor_mass_kg * sum(v * v for v in plant.rotor_v)
        for a, sign in ((0, 1), (1, -1)):
            energy += 0.5 * plant.axis_mass_kg[a] * plant.xy_v[a] ** 2
            energy += 0.5 * self.modal_mass_kg[a] * self.frame_v_m_s[a] ** 2
            energy += 0.5 * self.frame_stiffness_n_m[a] * self.frame_m[a] ** 2
            relative = plant.xy[a] - self.frame_m[a]
            for i in (0, 1):
                extension = 0.5 * (plant.pos[i] + sign * plant.pos[i + 2]) - relative
                energy += 0.25 * self.span_stiffness_n_m[a] * extension**2
        return energy

    def step(
        self,
        plant: CoreXYFeedback,
        h: float,
        drive: Sequence[float],
        drag: Sequence[float],
    ) -> tuple[float, float, float, float]:
        """Advance load and frame. Return A0,A1,B0,B1 midpoint speeds in m/s.

        The caller commits each rotor with pos += h*u and v = 2*u - v.
        Net shaft work is h*sum((drive[i] - drag[i]*u[i])*u[i]). Motor drag
        belongs in that work, so only rail, belt and frame losses accumulate
        in plant.dissipated_j. All forces and energies use the same midpoint.
        """
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError("Expected a positive finite mechanical time step")
        if len(drive) != 4 or len(drag) != 4 or not all(math.isfinite(v) for v in drive):
            raise ValueError("Expected four finite drives and four drag coefficients")
        if not all(math.isfinite(v) and v >= 0.0 for v in drag):
            raise ValueError("Motor drag must be finite and non-negative")
        if not self.enabled and drag[0] == drag[1] == drag[2] == drag[3]:
            # Exact legacy path for a rigid mount and identical winding drag.
            x0, x1 = plant._axis_step(0, 1, drive, drag[0], h)
            y0, y1 = plant._axis_step(1, -1, drive, drag[0], h)
            return x0 + y0, x1 + y1, x0 - y0, x1 - y1

        half = 0.5 * h
        kx, ky = 0.5 * self.span_stiffness_n_m[0], 0.5 * self.span_stiffness_n_m[1]
        cx, cy = 0.5 * self.span_damping_ns_m[0], 0.5 * self.span_damping_ns_m[1]
        gx, gy = cx + half * kx, cy + half * ky
        # Eliminate the independent modal reaction at each axis. Under
        # resultant T, nozzle speed rises by h*T/(2m) and frame speed falls
        # by inv_f*T. Their difference is the rail speed z.
        alpha = 1.0 / (1.0 + h * self.modal_damping * self._omega + half * half * self._omega_sq)
        fx, fy = self.frame_m
        free_x = alpha * (self.frame_v_m_s[0] - half * self._omega_sq * fx)
        free_y = alpha * (self.frame_v_m_s[1] - half * self._omega_sq * fy)
        inv_fx = alpha * half * self._inverse_mass[0]
        inv_fy = alpha * half * self._inverse_mass[1]
        sx = 1.0 / (half / plant.axis_mass_kg[0] + inv_fx)
        sy = 1.0 / (half / plant.axis_mass_kg[1] + inv_fy)
        zx_free, zy_free = plant.xy_v[0] - free_x, plant.xy_v[1] - free_y
        bx, by = sx * zx_free, sy * zy_free
        xx, yy, xy = sx, sy, 0.0

        # Each end maps motor speeds to u=(A+B,A-B)/2. Unequal A/B drag
        # contributes off-diagonal impedance dA-dB in this basis. Invert
        # the two end blocks, retaining u = constant + P*diag(gx,gy)*z.
        pos, vel = plant.pos, plant.rotor_v
        x, y = plant.xy[0] - fx, plant.xy[1] - fy
        rotor = 4.0 * plant.rotor_mass_kg / h
        ends = []
        for i in (0, 1):
            j = i + 2
            da, db = drag[i], drag[j]
            a = rotor + da + db
            det0 = (rotor + 2.0 * da) * (rotor + 2.0 * db)
            inv = 1.0 / (det0 + a * (gx + gy) + gx * gy)
            pxx, pxy, pyy = (a + gy) * inv, (db - da) * inv, (a + gx) * inv
            tx = kx * (0.5 * (pos[i] + pos[j]) - x)
            ty = ky * (0.5 * (pos[i] - pos[j]) - y)
            rx = 0.5 * rotor * (vel[i] + vel[j]) + drive[i] + drive[j] - tx
            ry = 0.5 * rotor * (vel[i] - vel[j]) + drive[i] - drive[j] - ty
            ux, uy = pxx * rx + pxy * ry, pxy * rx + pyy * ry
            ends.append((ux, uy, pxx, pxy, pyy))
            bx += tx + gx * ux
            by += ty + gy * uy
            xx += gx * (det0 + a * gy) * inv
            yy += gy * (det0 + a * gx) * inv
            xy -= gx * gy * pxy

        zx, zy = _rail_speeds(plant, xx, xy, yy, bx, by)
        vfx = free_x - inv_fx * sx * (zx - zx_free)
        vfy = free_y - inv_fy * sy * (zy - zy_free)
        for axis, vf, vq in ((0, vfx, zx + vfx), (1, vfy, zy + vfy)):
            self.frame_m[axis] += h * vf
            self.frame_v_m_s[axis] = 2.0 * vf - self.frame_v_m_s[axis]
            plant.xy[axis] += h * vq
            plant.xy_v[axis] = 2.0 * vq - plant.xy_v[axis]
        self.peak_frame_m = max(self.peak_frame_m, math.hypot(*self.frame_m))
        losses = self.frame_damping_ns_m[0] * vfx * vfx + self.frame_damping_ns_m[1] * vfy * vfy
        v0 = plant._friction_speed
        losses += plant._friction * (zx * math.tanh(zx / v0) + zy * math.tanh(zy / v0))
        speeds = []
        for ux, uy, pxx, pxy, pyy in ends:
            ux += pxx * gx * zx + pxy * gy * zy
            uy += pxy * gx * zx + pyy * gy * zy
            losses += cx * (ux - zx) ** 2 + cy * (uy - zy) ** 2
            speeds.append((ux + uy, ux - uy))
        plant.dissipated_j += h * losses
        return speeds[0][0], speeds[1][0], speeds[0][1], speeds[1][1]

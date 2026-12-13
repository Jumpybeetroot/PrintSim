"""Plan-only filament timing on the captured shaped XY grid."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

import numpy as np

_MAX_LEAD_S = 0.004
_RATE_CHANGE = 0.30
_MAX_TRANSFER = 0.08


@dataclass(frozen=True)
class PressurePlan:
    """Explicit opt-in for a causal policy on the same shaped XY sample grid.

    For a continued material pass set initial_compression_m from the preceding
    MaterialState. No measured position, flow, width, or tracking error is used.
    """

    shaped_mm: np.ndarray
    initial_compression_m: float | None = None


def score_pressure(window, samples, shaped):
    """Score pressure-e-v1 against an existing trace without a new motion replay."""
    from .firmware_print import score_print

    return score_print(window, samples, shaped_mm=PressurePlan(shaped))


class _PressureSchedule:
    """Advance requested E only against *past* simulated nozzle-flow deficits."""

    def __init__(self, window, plan, times, xy):
        from printsim.thermal.pressure_advance import ToolpathPressureTracker

        initial = plan.initial_compression_m
        if initial is None:
            initial = -window.segments[0].debt_mm * 1e-3
        if not math.isfinite(initial):
            raise ValueError("Expected finite initial compression")
        self.tracker = ToolpathPressureTracker(window.pressure, initial_compression_m=initial)
        self.times = times
        # At t[j], only the completed interval (j-1,j] is visible. In
        # particular a fractional segment boundary must not interpolate into
        # the next control tick.
        self.speed = np.r_[0.0, np.hypot(*np.diff(xy, axis=0).T) / np.diff(times)]

    def schedule(self, segment, local, base, dt, summary):
        model = self.tracker.model
        feed = segment.de_mm
        printing = segment.deposit_e_mm > 0
        cap = summary["flow_rate_limit_mm_s"]
        ratio = feed / segment.length_mm if printing else 0.0
        eligible = printing and not segment.debt_mm and len(dt) > 1
        if eligible and segment.feed_mm_s * ratio > cap:
            summary["over_limit_segments"] += 1
            eligible = False
        # Leave a configured PA in control to the extent that it already
        # accounts for the nominal pressure time constant.
        tau = model.tangent_pressure_advance_s
        gain = max(0.0, 1.0 - segment.pa_s / tau) if tau > 0 and eligible else 0.0
        ticks = np.searchsorted(self.times, local[:-1], side="right") - 1
        weights = base.copy()
        advance = done = 0.0
        limited = False
        for j, (part, step) in enumerate(zip(base, dt)):
            done += part
            if gain and part > 0:
                predicted, _ = model.outflow_and_slope(self.tracker.compression_m)
                demand = self.speed[max(0, ticks[j])] * ratio
                nominal = part * feed / step
                deficit = (demand - 1000 * predicted) / max(demand, nominal)
                change = part * _RATE_CHANGE * gain * max(-1.0, min(1.0, deficit))
                # Advance is in fractions of this leg's signed E. The
                # remaining source E must always fund the entire repayment,
                # using at most 30% of any later tick. Never postpone supply
                # beyond nominal or carry early feed into a travel/retract.
                remaining = max(0.0, 1.0 - done) if j + 1 < len(dt) else 0.0
                room = max(0.0, (cap - nominal) * step / feed)
                requested = advance + change
                next_advance = max(
                    0.0, min(requested, advance + room, _MAX_TRANSFER, _RATE_CHANGE * remaining)
                )
                limited |= abs(next_advance - requested) > 1e-14
                weights[j] = max(0.0, part + (next_advance - advance))
                advance = next_advance
                summary["peak_transfer_fraction"] = max(summary["peak_transfer_fraction"], float(advance))
            # A separate forward model, including pulls, primes and travel
            # leakage. It uses only the commands already scheduled.
            de = feed * weights[j] * 1e-3
            if printing:
                v = de / step
                self.tracker.advance_extrusion_segment(0, step, 0, v, v, v, 0, 1.0, segment.pa_s)
            else:
                self.tracker.advance_non_extrusion_segment(step, de)
        summary["limited_segments"] += int(limited)
        return weights


class ExtrusionSchedule:
    """Reweight an existing E move without shifting filament across its boundaries.

    No measured nozzle position, replay feedback or deposited width is available
    here. All constraints act on the source filament schedule, before normal PA.
    """

    def __init__(self, window, times, shaped_mm):
        plan = shaped_mm if isinstance(shaped_mm, PressurePlan) else None
        shaped = np.asarray(plan.shaped_mm if plan else shaped_mm, dtype=float)
        if (
            shaped.shape != (len(times) - 1, 2)
            or not np.isfinite(shaped).all()
            or not np.allclose(np.diff(times), times[1], rtol=1e-6, atol=1e-10)
        ):
            raise ValueError("Expected finite shaped XY pairs on the complete regular replay grid")
        start = np.asarray(window.segments[0].start_mm[:2])
        end = np.asarray(window.segments[-1].end_mm[:2])
        if not np.allclose(shaped[-1], end - start, rtol=0, atol=1e-5):
            raise ValueError("Shaped XY has not settled at the projected endpoint")
        self.times = times
        self.xy = np.vstack(([0.0, 0.0], shaped))
        policy = "pressure-e-v1" if plan else "shaped-e-v1"
        self.pressure = _PressureSchedule(window, plan, times, self.xy) if plan else None
        self.hash = hashlib.sha256(policy.encode("ascii"))
        self.tau_s = window.pressure.tangent_pressure_advance_s
        self.flow_rate_mm_s = window.flow_limit_mm3_s / (window.pressure.filament_area_m2 * 1e6)
        self.summary = dict(
            policy=policy,
            shaped_sha256=hashlib.sha256(shaped.astype("<f8").tobytes()).hexdigest(),
            max_lead_ms=1000 * _MAX_LEAD_S,
            max_transfer_fraction=_MAX_TRANSFER,
            rate_change_limit_pct=_RATE_CHANGE * 100,
            flow_rate_limit_mm_s=self.flow_rate_mm_s,
            compensated_segments=0,
            limited_segments=0,
            peak_e_rate_mm_s=0.0,
            peak_deposition_rate_mm_s=0.0,
            nominal_peak_deposition_rate_mm_s=0.0,
            max_segment_peak_increase_pct=0.0,
            max_e_residual_mm=0.0,
        )

        if plan:
            self.summary.pop("max_lead_ms")
            self.summary.update(
                peak_transfer_fraction=0.0,
                over_limit_segments=0,
                initial_compression_m=self.pressure.tracker.compression_m,
                tangent_pressure_advance_s=self.tau_s,
            )

    def _shape(self, segment, local, base, dt):
        if self.pressure is not None:
            return self.pressure.schedule(segment, local, base, dt, self.summary)
        # Preserve the exact repayment timing even on mixed prime/deposit moves.
        if not segment.deposit_e_mm or segment.debt_mm > 0 or len(dt) < 2:
            return base
        path = np.column_stack([np.interp(local, self.times, v) for v in self.xy.T])
        distance = np.hypot(*np.diff(path, axis=0).T)
        length = distance.sum()
        if not math.isfinite(length) or length <= 1e-12:
            return base
        # Shaped arc progress u is monotone. The lead u + k*u*(1-u)
        # preserves both endpoints. Its derivative is in [1-k,1+k].
        # Subtract explicit slicer PA before allocating residual lead.
        lead = min(_MAX_LEAD_S, max(0.0, self.tau_s - segment.pa_s))
        k = min(_RATE_CHANGE, 4 * lead / (local[-1] - local[0]))
        progress = np.r_[0.0, distance.cumsum() / length]
        candidate = np.diff(progress + k * progress * (1 - progress))
        candidate = np.maximum(candidate, 0.0)
        candidate /= candidate.sum()

        # Blend once for the entire leg. Per-tick clipping then normalizing
        # could undo the speed limit or create filament at a seam.
        delta = candidate - base
        change = np.max(np.abs(delta / dt))
        peak = np.max(base / dt)
        transfer = np.max(np.abs(np.cumsum(delta)))
        gain = min(
            1.0,
            _RATE_CHANGE * peak / change if change else 1.0,
            _MAX_TRANSFER / transfer if transfer else 1.0,
        )
        rising = delta > 0
        if rising.any():
            # Never increase a source peak already above the modeled flow limit.
            cap = max(peak, self.flow_rate_mm_s / segment.de_mm)
            gain = min(gain, max(0.0, np.min((cap * dt[rising] - base[rising]) / delta[rising])))
        if gain < 1:
            self.summary["limited_segments"] += 1
        return (1 - gain) * base + gain * candidate

    def schedule(self, segment, local, base):
        dt = np.diff(local)
        weights = self._shape(segment, local, base, dt)
        increments = segment.de_mm * weights
        residual = abs(math.fsum(increments) - segment.de_mm)
        peak = float(np.max(np.abs(increments / dt)))
        old = float(np.max(np.abs(segment.de_mm * base / dt)))
        if (
            not np.isfinite(increments).all()
            or np.any(weights < 0)
            or residual > 1e-10 * max(1.0, abs(segment.de_mm))
            or peak > (1 + _RATE_CHANGE) * old + 1e-10
        ):
            raise ArithmeticError("Invalid bounded extrusion schedule")
        self.hash.update(struct.pack("<II", segment.line, len(dt)))
        self.hash.update(local.astype("<f8").tobytes())
        self.hash.update(increments.astype("<f8").tobytes())
        s = self.summary
        changed = not np.array_equal(weights, base)
        s["compensated_segments"] += int(changed)
        s["max_e_residual_mm"] = max(s["max_e_residual_mm"], residual)
        s["peak_e_rate_mm_s"] = max(s["peak_e_rate_mm_s"], peak)
        if segment.deposit_e_mm:
            s["peak_deposition_rate_mm_s"] = max(s["peak_deposition_rate_mm_s"], peak)
            s["nominal_peak_deposition_rate_mm_s"] = max(s["nominal_peak_deposition_rate_mm_s"], old)
            s["max_segment_peak_increase_pct"] = max(
                s["max_segment_peak_increase_pct"], 100 * (peak / old - 1)
            )
        return weights, dict(
            e_compensated=changed,
            scheduled_e_mm=math.fsum(increments),
            peak_e_rate_mm_s=peak,
            nominal_peak_e_rate_mm_s=old,
        )

    def report(self):
        return dict(self.summary, schedule_sha256=self.hash.hexdigest())

"""Observe existing integrator substeps without scheduling any new plant events."""

from __future__ import annotations

import hashlib

import numpy as np

from .firmware_inputs import read_plan
from .firmware_metrology import measure_path

RATE_HZ = 8000
WINDOW_S = 0.015


def _closest_pair(peak, trace, actual, nominal):
    """Locate the two points defining the worst measurement for the report."""
    missed = trace["missed_um"][peak] >= trace["departure_um"][peak]
    query, path = (nominal[peak], actual) if missed else (actual[peak], nominal)
    # The lab window is exactly 120 sample periods on either side.
    reach = round(WINDOW_S * RATE_HZ)
    lo = max(0, peak - reach)
    segment = path[lo : peak + reach + 1]
    delta = np.diff(segment, axis=0)
    den = (delta * delta).sum(axis=1)
    num = ((query - segment[:-1]) * delta).sum(axis=1)
    weight = np.divide(num, den, out=np.zeros_like(den), where=den > 0).clip(0, 1)
    points = segment[:-1] + weight[:, None] * delta
    distance = np.linalg.norm(query - points, axis=1)
    i = int(distance.argmin())
    if abs(1000 * distance[i] - trace["contour_um"][peak]) > 1e-7:
        raise ArithmeticError("Contour detail does not match the reported peak")
    return dict(
        direction="missed" if missed else "departure",
        query_mm=query.tolist(),
        nearest_mm=points[i].tolist(),
        query_ms=1000 * peak / RATE_HZ,
        nearest_ms=float(1000 * (lo + i + weight[i]) / RATE_HZ),
    )


class PathObserver:
    """Record position at solver boundaries, then resample on the Klippy trace grid."""

    def __init__(self, plant):
        self.points = []
        self(plant.clock, plant.xy)

    def __call__(self, clock, xy):
        self.points.append((clock, 1000 * xy[0], 1000 * xy[1]))

    def finish(self, inputs, samples):
        # Pre-IRQ samples end at the last live tick, including a faulting tick.
        # Never extend the trace through post-IRQ SPI or harness shutdown.
        hz = inputs.clock_hz
        stop = inputs.period * len(samples)
        clk, x, y = np.asarray(self.points, dtype=float).T
        if clk[0] != 0 or clk[-1] < stop or np.any(np.diff(clk) <= 0):
            raise ArithmeticError("Plant observation missed a solver boundary")
        n = stop * RATE_HZ // hz
        ticks = np.arange(n + 1) * (hz / RATE_HZ)
        plan_ticks, channels = read_plan(inputs.motion, hz)
        actual = np.column_stack([np.interp(ticks, clk, axis) for axis in (x, y)])
        nominal = np.column_stack([np.interp(ticks, plan_ticks, axis) for axis in channels[2:]])
        t = ticks / hz
        reading = measure_path(t, actual, nominal, window_s=WINDOW_S)
        trace = reading["trace"]
        metrics = {k: float(v) for k, v in reading["metrics"].items() if v is not None}
        temporal = 1000 * np.linalg.norm(actual - nominal, axis=1)
        metrics["peak_sampled_nominal_um"] = float(temporal.max())
        digest = hashlib.sha256()
        for signal in (t, actual, nominal, trace["departure_um"], trace["missed_um"]):
            digest.update(np.asarray(signal, dtype="<f8").tobytes())
        # Preserve narrow peaks on the controller-rate charts. Each bucket
        # includes its right endpoint, with t=0 also included in the first.
        lo = 0
        for j, row in enumerate(samples, 1):
            hi = j * inputs.period * RATE_HZ // hz + 1
            row["contour_um"] = [float(trace[k][lo:hi].max()) for k in ("departure_um", "missed_um")]
            lo = hi
        peak = int(np.argmax(trace["contour_um"]))
        radius = round(0.004 * RATE_HZ)
        detail = [
            dict(
                t_ms=float(t[i] * 1000),
                nominal_mm=nominal[i].tolist(),
                actual_mm=actual[i].tolist(),
                departure_um=float(trace["departure_um"][i]),
                missed_um=float(trace["missed_um"][i]),
                temporal_um=float(temporal[i]),
            )
            for i in range(max(0, peak - radius), min(n, peak + radius) + 1)
        ]
        return metrics, dict(
            rate_hz=RATE_HZ,
            window_s=WINDOW_S,
            count=n + 1,
            trace_sha256=digest.hexdigest(),
            peak_detail=detail,
            closest_pair=_closest_pair(peak, trace, actual, nominal),
        )

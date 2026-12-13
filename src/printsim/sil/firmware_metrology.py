"""Time-local contour metrology for uniform XY samples from the firmware lab.

Each sample projects onto the other polyline restricted to +/- window_s.
This removes modest along-path delay without snapping to a distant lap.
Both directions matter. A corner cut can leave the nozzle near either leg
while the nominal corner itself is much farther from the executed path.
"""

from __future__ import annotations

import math

import numpy as np


# Bound the temporary distance / projection buffers independently of trace
# duration. A strided window on the target is a view, never an NxN array.
_TILE_ELEMENTS = 32_768


def _project_um(query: np.ndarray, target: np.ndarray, reach: float) -> np.ndarray:
    """Closest Euclidean distance to a local polyline. Reach is in samples."""
    n = len(query)
    if np.array_equal(query, target):
        return np.zeros(n)
    if not reach or np.all(target == target[0]):
        return 1000.0 * np.hypot(*(query - target).T)
    radius = math.ceil(reach)
    width = 2 * radius
    # Endpoint repeats extend the time axis without adding geometry.
    x, y = np.pad(target.T, ((0, 0), (radius, radius)), mode="edge")
    dx, dy = np.diff(x), np.diff(y)
    length_sq = dx * dx + dy * dy
    # Zero-length segments project to their shared endpoint.
    length_sq[length_sq == 0.0] = 1.0

    def windows(values: np.ndarray) -> np.ndarray:
        return np.lib.stride_tricks.sliding_window_view(values, width)[:n]

    sx, sy, vx, vy, nx, ny = map(windows, (x, y, dx, dy, dx / length_sq, dy / length_sq))
    result = np.empty(n, dtype=float)
    rows = max(1, _TILE_ELEMENTS // width)
    excess = radius - reach
    for start in range(0, n, rows):
        block = slice(start, start + rows)
        # Each row covers segments [i-radius, i+radius). dot is the
        # fraction along each segment of the unconstrained projection.
        rx = query[block, 0, None] - sx[block]
        ry = query[block, 1, None] - sy[block]
        dot = rx * nx[block] + ry * ny[block]
        np.clip(dot, 0.0, 1.0, out=dot)
        if excess:
            # Intersect the first and last segments with the exact time
            # window. Rounding it outwards would favor faster paths.
            np.maximum(dot[:, 0], excess, out=dot[:, 0])
            np.minimum(dot[:, -1], 1.0 - excess, out=dot[:, -1])
        rx -= dot * vx[block]
        ry -= dot * vy[block]
        rx *= rx
        ry *= ry
        rx += ry
        result[block] = np.min(rx, axis=1)
    return np.sqrt(result) * 1000.0


def _point_weights(path: np.ndarray) -> np.ndarray:
    """Split each traveled segment length evenly between its endpoints."""
    length = np.hypot(*np.diff(path, axis=0).T)
    weight = np.zeros(len(path), dtype=float)
    weight[1:] = 0.5 * length
    weight[:-1] += 0.5 * length
    return weight


def _weighted_p95(values: np.ndarray, weights: np.ndarray) -> float:
    if not np.any(weights):
        return float(np.percentile(values, 95))
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    i = np.searchsorted(cumulative, 0.95 * cumulative[-1])
    return float(values[order[i]])


def _residual_ring_um(actual: np.ndarray, reference: np.ndarray, reach: float) -> float | None:
    # Find the final continuous hold, even if this point was visited earlier.
    moving = np.flatnonzero(np.any(np.abs(reference - reference[-1]) > 1e-9, axis=1))
    if not moving.size:
        return None
    first = int(moving[-1]) + 1 + math.ceil(reach)
    tail = actual[first:]
    if len(tail) < max(3, math.ceil(reach) + 1):
        return None
    center = np.mean(tail - tail[0], axis=0)
    return float(np.max(np.hypot(*(tail - tail[0] - center).T)) * 1000.0)


def measure_path(
    time_s: np.ndarray,
    actual_mm: np.ndarray,
    reference_mm: np.ndarray,
    *,
    window_s: float = 0.015,
) -> dict:
    """Measure symmetric sampled point-to-segment error on an aligned grid.

    Time must be strictly increasing and uniform. Both inputs are finite
    (N, 2) positions in mm. departure_um projects actual points onto the
    nominal path, missed_um does the reverse. contour_um is their pointwise
    maximum. Its RMS is over samples and peak_contour_ms uses the supplied
    time axis. p95_contour_um pools both directed traces weighted by distance
    traveled along their source path, with equal weights if both are static.

    residual_ring_um is peak displacement about the actual mean during the
    final nominal hold. Discard one full window after the last move. Require
    at least a further window and three samples, otherwise return None. This
    excludes static bias but includes any remaining drift or oscillation.

    Matching is local in time. Repeated visits within a single window can
    still be ambiguous. The peak is over the supplied sample points, so it
    cannot recover corners absent from the input traces.
    """
    time = np.asarray(time_s, dtype=float)
    actual = np.asarray(actual_mm, dtype=float)
    reference = np.asarray(reference_mm, dtype=float)
    if time.ndim != 1 or time.size == 0 or not np.isfinite(time).all():
        raise ValueError("Expected a nonempty finite time vector")
    if actual.shape != (len(time), 2) or reference.shape != actual.shape:
        raise ValueError("Expected aligned (N, 2) actual and reference XY positions")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("XY positions must be finite")
    if not math.isfinite(window_s) or window_s < 0.0:
        raise ValueError("window_s must be finite and non-negative")
    reach = 0.0
    if len(time) > 1:
        dt = (time[-1] - time[0]) / (len(time) - 1)
        delta = np.diff(time)
        if np.any(delta <= 0.0) or not np.allclose(delta, dt, rtol=1e-7, atol=1e-13):
            raise ValueError("Expected strictly increasing uniform time samples")
        reach = min(float(window_s / dt), len(time) - 1)
        if abs(reach - round(reach)) < 1e-10:
            reach = float(round(reach))

    departure = _project_um(actual, reference, reach)
    missed = _project_um(reference, actual, reach)
    contour = np.maximum(departure, missed)
    peak = int(np.argmax(contour))
    actual_weight, ref_weight = _point_weights(actual), _point_weights(reference)
    return {
        "metrics": {
            "peak_contour_um": float(contour[peak]),
            "rms_contour_um": float(np.sqrt(np.mean(contour * contour))),
            "peak_departure_um": float(np.max(departure)),
            "peak_missed_um": float(np.max(missed)),
            "peak_contour_ms": float(time[peak] * 1000.0),
            "p95_contour_um": _weighted_p95(
                np.concatenate((departure, missed)), np.concatenate((actual_weight, ref_weight))
            ),
            "residual_ring_um": _residual_ring_um(actual, reference, reach),
            "actual_length_mm": float(np.sum(actual_weight)),
            "reference_length_mm": float(np.sum(ref_weight)),
        },
        "trace": {"departure_um": departure, "missed_um": missed, "contour_um": contour},
    }

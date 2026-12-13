"""Analytical checks and an independent scalar oracle for firmware path metrology."""

import math

import numpy as np
import pytest

from printsim.sil.firmware_metrology import measure_path


def test_pure_delay_is_separate_from_geometric_departure():
    time = np.arange(800) / 8000.0

    # A stopped start and finish keep the complete trajectory in both traces.
    def line(t):
        x = np.clip((t - 0.020) * 100.0, 0.0, 5.0)
        return np.column_stack((x, 0.75 * x))

    reference = line(time)
    actual = line(time - 0.010)
    local = measure_path(time, actual, reference)
    assert local["metrics"]["peak_contour_um"] == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(local["trace"]["missed_um"], 0.0, atol=1e-9)
    synchronous = measure_path(time, actual, reference, window_s=0.0)
    assert synchronous["metrics"]["peak_contour_um"] == pytest.approx(1250.0)
    # Only 6.05 of the 10 ms of along-path delay are within the window.
    clipped = measure_path(time, actual, reference, window_s=0.00605)
    expected_um = 125.0 * (10.0 - 6.05)
    assert clipped["metrics"]["peak_departure_um"] == pytest.approx(expected_um)
    assert clipped["metrics"]["peak_missed_um"] == pytest.approx(expected_um)


def test_subsample_projection_uses_segments_and_exact_fractional_boundaries():
    time = np.arange(11) * 0.001
    target = np.column_stack((np.arange(11, dtype=float), np.zeros(11)))
    actual = target + [0.5, 0.025]
    wide = measure_path(time, actual, target, window_s=0.00075)
    np.testing.assert_allclose(wide["trace"]["departure_um"][:-1], 25.0, atol=1e-10)
    np.testing.assert_allclose(wide["trace"]["missed_um"][1:], 25.0, atol=1e-10)
    # The target path ends at X=10. Extrapolation is forbidden.
    assert wide["trace"]["departure_um"][-1] == pytest.approx(math.hypot(500, 25))
    narrow = measure_path(time, actual, target, window_s=0.0002)
    np.testing.assert_allclose(narrow["trace"]["contour_um"][1:-1], math.hypot(300, 25))


def test_chamfer_misses_the_nominal_corner_by_more_than_its_departure():
    reference = [[-1, 0], [-0.5, 0], [0, 0], [0, 0.5], [0, 1]]
    cut = [[-1, 0], [-0.5, 0], [-0.25, 0.25], [0, 0.5], [0, 1]]
    time = 0.3 + np.arange(5) * 0.001
    result = measure_path(time, cut, reference)
    trace = result["trace"]
    metrics = result["metrics"]
    assert metrics["peak_departure_um"] == pytest.approx(250.0)
    assert metrics["peak_missed_um"] == pytest.approx(500 / math.sqrt(2))
    assert metrics["peak_contour_um"] == metrics["peak_missed_um"]
    assert metrics["peak_contour_ms"] == pytest.approx(302.0)
    assert metrics["rms_contour_um"] == pytest.approx(500 / math.sqrt(10))
    np.testing.assert_array_equal(
        trace["contour_um"], np.maximum(trace["departure_um"], trace["missed_um"])
    )
    reversed_result = measure_path(time, reference, cut)
    np.testing.assert_array_equal(trace["contour_um"], reversed_result["trace"]["contour_um"])
    assert metrics["peak_missed_um"] == reversed_result["metrics"]["peak_departure_um"]


@pytest.mark.parametrize(
    "reference,excursion",
    [
        # Return pass along the same line.
        ([[0, 0], [1, 0], [2, 0], [3, 0], [2, 0], [1, 0]], [3, 0]),
        # A later vertical leg crosses the earlier horizontal one.
        ([[-1, 0], [0, 0], [1, 0], [1, 2], [0, 2], [0, -1]], [0, 1]),
    ],
)
def test_time_locality_prevents_a_remote_pass_from_hiding_error(reference, excursion):
    actual = np.array(reference, dtype=float)
    actual[1] = excursion
    time = np.arange(len(actual)) / 1000
    local = measure_path(time, actual, reference, window_s=0.001)
    assert local["trace"]["departure_um"][1] == pytest.approx(1000)
    global_result = measure_path(time, actual, reference, window_s=0.010)
    assert global_result["trace"]["departure_um"][1] == pytest.approx(0, abs=1e-10)


def test_distance_percentile_resists_dilution_by_a_long_stationary_tail():
    time = np.arange(1001) / 1000.0
    reference = np.column_stack((np.minimum(np.arange(len(time)), 10.0), np.zeros(len(time))))
    actual = reference.copy()
    actual[1:10, 1] = 0.1
    result = measure_path(time, actual, reference)
    assert np.percentile(result["trace"]["contour_um"], 95) == 0.0
    assert result["metrics"]["p95_contour_um"] == pytest.approx(100.0)
    assert result["metrics"]["reference_length_mm"] == pytest.approx(10.0)
    assert result["metrics"]["actual_length_mm"] == pytest.approx(8 + 2 * math.hypot(1, 0.1))


@pytest.mark.parametrize("n", [1, 37, 4097])
def test_repeated_stationary_coordinates_and_static_bias(n):
    time = np.arange(n) / 8000.0
    reference = np.tile([50.0, 25.0], (n, 1))
    actual = reference + [0.003, -0.004]
    data = measure_path(time, actual, reference)
    for array in data["trace"].values():
        assert array.shape == (n,)
        np.testing.assert_allclose(array, 5.0, atol=1e-9)
    assert data["metrics"]["p95_contour_um"] == pytest.approx(5.0)
    assert data["metrics"]["residual_ring_um"] is None
    assert data["metrics"]["peak_contour_ms"] == 0.0


def test_residual_hold_discards_lag_and_static_bias():
    time = np.arange(135) * 0.001
    reference = np.column_stack((np.minimum(np.arange(len(time)), 10), np.zeros(len(time))))
    actual = reference + [0.21, -0.12]
    actual[10:15, 0] -= 1.0  # Settling within the allowed timing window.
    still = measure_path(time, actual, reference, window_s=0.005)
    assert still["metrics"]["residual_ring_um"] == 0.0
    # Six full cycles in the post-grace observation window.
    actual[15:, 1] += np.cos(np.arange(120) * math.tau / 20) * 0.005
    ring = measure_path(time, actual, reference, window_s=0.005)
    assert ring["metrics"]["residual_ring_um"] == pytest.approx(5.0)
    short = measure_path(time[:20], actual[:20], reference[:20], window_s=0.005)
    assert short["metrics"]["residual_ring_um"] is None


def _oracle(time, query, target, window):
    """Clip each candidate in seconds first, then project onto its XY geometry."""
    results = []
    for t, q in zip(time, query):
        best = math.inf
        for j, (t0, t1) in enumerate(zip(time, time[1:])):
            left, right = max(t0, t - window), min(t1, t + window)
            if left > right:
                continue
            velocity = (target[j + 1] - target[j]) / (t1 - t0)
            a = target[j] + (left - t0) * velocity
            b = target[j] + (right - t0) * velocity
            vector = b - a
            fraction = 0.0 if np.array_equal(a, b) else ((q - a) @ vector) / (vector @ vector)
            projected = a + max(0.0, min(1.0, fraction)) * vector
            best = min(best, math.dist(q, projected))
        results.append(best * 1000)
    return results


@pytest.mark.parametrize("reach", [0.0, 0.25, 1.0, 3.25, 12.0, 99.0])
def test_arbitrary_paths_match_independent_scalar_time_clipping(reach):
    rng = np.random.default_rng(161803)
    actual, reference = rng.normal(size=(2, 27, 2)).cumsum(axis=1)
    actual[7:11] = actual[6]
    reference[15:20] = reference[14]
    time = np.arange(len(actual)) / 8000.0
    window = reach / 8000
    result = measure_path(time, actual, reference, window_s=window)
    for key, source, target in (("departure_um", actual, reference), ("missed_um", reference, actual)):
        np.testing.assert_allclose(result["trace"][key], _oracle(time, source, target, window), atol=1e-9)


def test_long_uniform_trace_keeps_the_same_distances_at_tile_boundaries():
    time = np.arange(96_000) / 8000.0
    reference = np.column_stack((time * 10.0, np.zeros_like(time)))
    actual = reference + [0, 0.015]
    result = measure_path(time, actual, reference)
    np.testing.assert_allclose(result["trace"]["contour_um"], 15.0, atol=1e-9)
    assert result["metrics"]["residual_ring_um"] is None


@pytest.mark.parametrize("times", [[], [1, 1], [0, 2, 1], [0, 1, 3], [0, np.inf]])
def test_invalid_time_grid(times):
    path = np.zeros((len(times), 2))
    with pytest.raises(ValueError, match="time"):
        measure_path(times, path, path)


@pytest.mark.parametrize("window", [-0.01, np.nan, np.inf])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="window_s"):
        measure_path([0.0], [[0, 0]], [[1, 1]], window_s=window)


def test_unaligned_or_nonfinite_positions():
    with pytest.raises(ValueError, match="aligned"):
        measure_path([0, 1], [[1, 2]], [[3, 4], [5, 6]])
    with pytest.raises(ValueError, match="finite"):
        measure_path([0], [[np.nan, 2]], [[1, 2]])

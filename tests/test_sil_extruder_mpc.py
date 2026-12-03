"""Tests for real compiled Kalico `kin_extruder.c` PA & real `control_mpc.py` SIL bridge."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from printsim.sil.kalico_extruder_mpc import (
    CompiledKalicoExtruder,
    is_kalico_extruder_available,
    run_kalico_extruder_mpc_bench,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
KALICO_REPO = REPO_ROOT.parent / "kalico"

_REQUIRES_KALICO_EXT = pytest.mark.skipif(
    not is_kalico_extruder_available(KALICO_REPO),
    reason="Requires readable local sibling Kalico repo (kin_extruder.c, control_mpc.py) and gcc",
)


@_REQUIRES_KALICO_EXT
def test_compiled_kin_extruder_pa_models_monotonic_and_distinct():
    """Real Kalico `kin_extruder.c` executes linear, tanh, and recipr PA models accurately."""
    ext = CompiledKalicoExtruder(KALICO_REPO)

    # Single trapezoid extrusion burst: 0 -> 25 mm/s over 0.05 s, cruise 0.5 s, decel 0.05 s
    t_acc = 0.05
    v_cruise = 25.0
    a_e = v_cruise / t_acc
    d_acc = 0.5 * a_e * t_acc**2
    t_c = 0.50
    d_c = v_cruise * t_c

    pt = [0.0, 0.2, 0.2 + t_acc, 0.2 + t_acc + t_c, 0.2 + 2 * t_acc + t_c]
    mt = [0.2, t_acc, t_c, t_acc, 0.2]
    se = [0.0, 0.0, d_acc, d_acc + d_c, 2 * d_acc + d_c]
    ar = [0.0, 1.0, 1.0, 1.0, 0.0]
    sv = [0.0, 0.0, v_cruise, v_cruise, 0.0]
    ha = [0.0, 0.5 * a_e, 0.0, -0.5 * a_e, 0.0]

    t_grid = np.linspace(0.0, 1.0, 1001)
    e_zero = ext.eval_moves(
        print_time_s=pt, move_t_s=mt, start_e_mm=se, axis_r=ar,
        start_v_mm_s=sv, half_accel_mm_s2=ha, t_grid_s=t_grid,
        model="linear", pa_params=(0.0,), smooth_time_s=0.020,
    )
    e_lin = ext.eval_moves(
        print_time_s=pt, move_t_s=mt, start_e_mm=se, axis_r=ar,
        start_v_mm_s=sv, half_accel_mm_s2=ha, t_grid_s=t_grid,
        model="linear", pa_params=(0.25,), smooth_time_s=0.020,
    )
    e_tanh = ext.eval_moves(
        print_time_s=pt, move_t_s=mt, start_e_mm=se, axis_r=ar,
        start_v_mm_s=sv, half_accel_mm_s2=ha, t_grid_s=t_grid,
        model="tanh", pa_params=(0.08, 0.55, 4.0), smooth_time_s=0.020,
    )
    e_rec = ext.eval_moves(
        print_time_s=pt, move_t_s=mt, start_e_mm=se, axis_r=ar,
        start_v_mm_s=sv, half_accel_mm_s2=ha, t_grid_s=t_grid,
        model="recipr", pa_params=(0.08, 0.60, 4.0), smooth_time_s=0.020,
    )

    # All models conserve total extruded filament at rest (t = 1.0 s)
    expected_total = 2 * d_acc + d_c
    for arr in (e_zero, e_lin, e_tanh, e_rec):
        assert np.all(np.isfinite(arr))
        assert abs(arr[-1] - expected_total) < 1e-4

    # During cruise (t = 0.5 s), linear PA advances more than zero-PA and nonlinear PA
    mid = 500
    assert e_lin[mid] > e_rec[mid] > e_zero[mid]
    assert e_lin[mid] > e_tanh[mid] > e_zero[mid]


@_REQUIRES_KALICO_EXT
def test_real_kalico_extruder_and_control_mpc_bench():
    """Real kin_extruder.c + ControlMPC closed-loop beats linear PA and reactive PID."""
    res = run_kalico_extruder_mpc_bench(KALICO_REPO)
    assert res.passed
    assert res.recipr_pa_peak_e_acc_mm_s2 < res.linear_pa_peak_e_acc_mm_s2
    assert res.recipr_vs_linear_acc_reduction_pct > 25.0
    assert math.isfinite(res.mpc_result.mpc_peak_droop_c)
    assert res.mpc_result.mpc_peak_droop_c < 1.0
    assert res.mpc_result.pid_peak_droop_c > 2.0
    assert res.mpc_result.droop_reduction_ratio >= 3.0

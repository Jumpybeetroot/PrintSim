"""Analytical & physical verification tests for the 2D CoreXY open-loop stepper SIL plant."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

from printsim.schema.printer import PrinterSpec
from printsim.sil.plant import FaultConfig, PlantParams
from printsim.sil.stepper_plant import (
    Stepper2DSimResult,
    StepperDriveParams,
    _spatial_stiffness_factors,
    simulate_2d_open_loop_stepper_plant,
    simulate_2d_trajectory_on_plant,
)

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _smooth_s_curve_move(
    t_s: np.ndarray,
    t0: float,
    dur: float,
    dx_mm: float,
    dy_mm: float,
    x0_mm: float = 150.0,
    y0_mm: float = 150.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum-jerk quintic polynomial 2D point-to-point move (C2 smooth)."""
    u = np.clip((t_s - t0) / max(dur, 1e-6), 0.0, 1.0)
    s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
    return x0_mm + dx_mm * s, y0_mm + dy_mm * s


@pytest.mark.parametrize("motors_per_belt,load_force_n", [(1, 60.0), (2, 100.0)])
def test_static_electrical_lag_matches_analytical_arcsin(
    motors_per_belt: int, load_force_n: float
) -> None:
    """Closed-form verification: theta_e = arcsin((F/2) * r_p / (N * tau_hold)) under steady load."""
    params = PlantParams(
        name="AnalyticalStaticBench",
        f_x_hz=180.0,
        f_y_hz=120.0,
        m_x_kg=0.25,
        m_y_kg=0.70,
        zeta_x=0.35,
        zeta_y=0.35,
        rail_friction_n=load_force_n,
        rail_friction_v0_m_s=1e-4,  # Sharp Coulomb plateau: tanh(20 mm/s / 0.1 mm/s) == 1.0
        motors_per_belt=motors_per_belt,
    )
    stepper = StepperDriveParams(
        holding_torque_nm=0.55,
        pole_pairs=50,
        rotor_inertia_kg_m2=8.2e-6,
        detent_torque_nm=0.0,  # Zero detent for exact closed-form check
        motors_per_belt=motors_per_belt,
        em_damping_scale=6.0,  # Well-damped settling to steady-state drag
    )
    t_s = np.linspace(0.0, 0.40, 401)
    # Slow constant-velocity Y traverse (20 mm/s -> 3.14 rad/s, deep in constant-torque region)
    v_y_mm_s = 20.0
    x_cmd = np.full_like(t_s, 150.0)
    y_cmd = 150.0 + v_y_mm_s * t_s

    res = simulate_2d_open_loop_stepper_plant(
        params,
        t_s,
        x_cmd,
        y_cmd,
        stepper=stepper,
        spatial_stiffness=False,
        dt_sim_s=5e-5,
    )

    # Exact closed-form CoreXY steady-state equilibrium:
    # Each belt (A and B) carries F_belt = F_y / 2, shared across N motors_per_belt
    f_belt = 0.5 * load_force_n
    expected_theta_e_rad = math.asin(
        (f_belt * params.pulley_radius_m) / (motors_per_belt * stepper.holding_torque_nm)
    )
    expected_theta_e_deg = math.degrees(expected_theta_e_rad)

    # Belt stretch at steady-state load: dy_belt = F_y / k_y
    ky = params.m_y_kg * (2.0 * math.pi * params.f_y_hz) ** 2
    dy_belt_m = load_force_n / ky
    dy_total_m = (float(y_cmd[-1]) - float(res.y_load_mm[-1])) * 1e-3
    dy_rotor_m = dy_total_m - dy_belt_m
    measured_theta_e_rad = stepper.pole_pairs * (dy_rotor_m / params.pulley_radius_m)
    measured_theta_e_deg = math.degrees(measured_theta_e_rad)

    assert not res.missed_step_detected
    assert measured_theta_e_deg == pytest.approx(expected_theta_e_deg, rel=0.005)
    # Peak electrical lag during damped ramp-in is at least steady-state and within ~5%
    assert res.max_electrical_lag_deg == pytest.approx(expected_theta_e_deg, rel=0.05)


def test_missed_step_detection_impossible_step_vs_normal_motion() -> None:
    """Instantaneous step beyond pull-out triggers missed_step_detected; smooth motion does not."""
    params = PlantParams(name="StepLossBench", motors_per_belt=1)
    stepper = StepperDriveParams(holding_torque_nm=0.55, motors_per_belt=1)
    t_s = np.linspace(0.0, 0.25, 251)

    # 1. Impossible instantaneous 15 mm step at t=0.02 s (>18 full electrical cycles!)
    x_step = np.where(t_s >= 0.02, 165.0, 150.0)
    y_const = np.full_like(t_s, 150.0)
    res_step = simulate_2d_open_loop_stepper_plant(
        params, t_s, x_step, y_const, stepper=stepper
    )
    assert res_step.missed_step_detected is True
    assert res_step.max_electrical_lag_deg > 90.0
    assert res_step.peak_torque_util_pct == pytest.approx(100.0)

    # 2. Normal smooth 20 mm move over 0.16 s (peak accel ~4500 mm/s^2)
    x_smooth, y_smooth = _smooth_s_curve_move(t_s, t0=0.02, dur=0.16, dx_mm=20.0, dy_mm=15.0)
    res_smooth = simulate_2d_open_loop_stepper_plant(
        params, t_s, x_smooth, y_smooth, stepper=stepper
    )
    assert res_smooth.missed_step_detected is False
    assert res_smooth.max_electrical_lag_deg < 45.0
    assert res_smooth.peak_torque_util_pct < 75.0
    assert res_smooth.max_tracking_err_um < 500.0


def test_48v_vs_24v_high_speed_torque_headroom() -> None:
    """48 V bus provides strictly higher high-speed pull-out torque & lower lag than 24 V."""
    st_24v = StepperDriveParams(
        holding_torque_nm=0.55,
        r_phase_ohm=1.2,
        l_phase_h=1.6e-3,
        i_rms_a=2.0,
        v_bus_v=24.0,
        motors_per_belt=1,
    )
    st_48v = dataclasses.replace(st_24v, v_bus_v=48.0)

    # Zero speed: both deliver full holding torque
    assert st_24v.available_torque_nm(0.0) == pytest.approx(0.55)
    assert st_48v.available_torque_nm(0.0) == pytest.approx(0.55)

    # High speed (120 rad/s ~ 764 mm/s on 20T GT2): 48 V retains much more pull-out torque
    t_24 = st_24v.available_torque_nm(120.0)
    t_48 = st_48v.available_torque_nm(120.0)
    assert t_48 > t_24
    assert t_48 > 1.5 * t_24

    # High-speed 2D diagonal move (~700 mm/s peak belt velocity): 48 V has lower electrical lag
    params = PlantParams(name="BusVoltageBench", motors_per_belt=1)
    t_s = np.linspace(0.0, 0.30, 301)
    x_cmd, y_cmd = _smooth_s_curve_move(t_s, t0=0.02, dur=0.20, dx_mm=65.0, dy_mm=45.0)
    res_24 = simulate_2d_open_loop_stepper_plant(params, t_s, x_cmd, y_cmd, stepper=st_24v)
    res_48 = simulate_2d_open_loop_stepper_plant(params, t_s, x_cmd, y_cmd, stepper=st_48v)

    assert res_48.max_electrical_lag_deg < res_24.max_electrical_lag_deg
    assert res_48.peak_torque_util_pct < res_24.peak_torque_util_pct


def test_awd_vs_2wd_lower_electrical_lag() -> None:
    """AWD (motors_per_belt=2) halves torque load per motor and reduces electrical lag vs 2WD."""
    params_2wd = PlantParams(name="2WD", motors_per_belt=1)
    params_awd = PlantParams(name="AWD", motors_per_belt=2)
    st_2wd = StepperDriveParams(holding_torque_nm=0.55, motors_per_belt=1, v_bus_v=48.0)
    st_awd = StepperDriveParams(holding_torque_nm=0.55, motors_per_belt=2, v_bus_v=48.0)

    t_s = np.linspace(0.0, 0.25, 251)
    x_cmd, y_cmd = _smooth_s_curve_move(t_s, t0=0.02, dur=0.14, dx_mm=30.0, dy_mm=30.0)

    res_2wd = simulate_2d_open_loop_stepper_plant(params_2wd, t_s, x_cmd, y_cmd, stepper=st_2wd)
    res_awd = simulate_2d_open_loop_stepper_plant(params_awd, t_s, x_cmd, y_cmd, stepper=st_awd)

    assert not res_2wd.missed_step_detected
    assert not res_awd.missed_step_detected
    assert res_awd.max_electrical_lag_deg < res_2wd.max_electrical_lag_deg
    assert res_awd.peak_torque_util_pct < res_2wd.peak_torque_util_pct


def test_from_printer_spec_monolith_awd_and_voron_2wd() -> None:
    """StepperDriveParams.from_printer_spec hydrates real example YAMLs accurately."""
    monolith = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    st_awd = StepperDriveParams.from_printer_spec(monolith)
    assert st_awd.motors_per_belt == 2
    assert st_awd.v_bus_v == pytest.approx(48.0)
    assert st_awd.pole_pairs == 50
    assert st_awd.i_rms_a == pytest.approx(2.2)
    assert st_awd.r_phase_ohm == pytest.approx(0.7)
    assert st_awd.l_phase_h == pytest.approx(0.6e-3)
    assert st_awd.rotor_inertia_kg_m2 == pytest.approx(6.8e-6)
    assert st_awd.holding_torque_nm == pytest.approx(0.65 * (2.2 / 2.8), rel=1e-3)

    voron = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    st_2wd = StepperDriveParams.from_printer_spec(voron)
    assert st_2wd.motors_per_belt == 1
    assert st_2wd.v_bus_v == pytest.approx(24.0)
    assert st_2wd.pole_pairs == 50
    assert st_2wd.i_rms_a == pytest.approx(1.45)
    assert st_2wd.r_phase_ohm == pytest.approx(1.2)
    assert st_2wd.l_phase_h == pytest.approx(1.5e-3)
    assert st_2wd.holding_torque_nm == pytest.approx(0.55 * (1.45 / 2.5), rel=1e-3)


def test_unified_wrapper_open_loop_and_foc_modes_and_frame_mode() -> None:
    """Unified wrapper runs both open_loop_stepper and foc_closed_loop with frame mode & JSON export."""
    params = PlantParams(
        name="UnifiedBench",
        motors_per_belt=2,
        frame_mode_freq_hz=75.0,
        frame_mode_damping=0.03,
        frame_mode_share_x=0.05,
        frame_mode_share_y=0.10,
    )
    t_s = np.linspace(0.0, 0.25, 251)
    x_cmd, y_cmd = _smooth_s_curve_move(t_s, t0=0.02, dur=0.14, dx_mm=25.0, dy_mm=20.0)

    res_ol = simulate_2d_trajectory_on_plant(
        params, t_s, x_cmd, y_cmd, drive_type="open_loop_stepper"
    )
    res_foc = simulate_2d_trajectory_on_plant(
        params, t_s, x_cmd, y_cmd, drive_type="foc_closed_loop"
    )

    assert isinstance(res_ol, Stepper2DSimResult)
    assert isinstance(res_foc, Stepper2DSimResult)
    assert res_ol.drive_mode == "open_loop_stepper"
    assert res_foc.drive_mode == "foc_closed_loop"

    for res in (res_ol, res_foc):
        assert len(res.t_s) == len(t_s)
        assert len(res.x_load_mm) == len(t_s)
        assert len(res.y_load_mm) == len(t_s)
        assert np.all(np.isfinite(res.x_load_mm))
        assert np.all(np.isfinite(res.y_load_mm))
        assert res.peak_frame_mode_um > 0.0
        assert res.max_tracking_err_um < 500.0
        # End position settles near target (175, 170) mm
        assert float(res.x_load_mm[-1]) == pytest.approx(175.0, abs=0.25)
        assert float(res.y_load_mm[-1]) == pytest.approx(170.0, abs=0.25)
        payload = res.to_dict()
        encoded = json.dumps(payload)
        assert payload["drive_mode"] == res.drive_mode
        assert len(encoded) > 10

    assert res_ol.max_electrical_lag_deg > 0.0
    assert res_foc.max_electrical_lag_deg == 0.0
    assert res_foc.missed_step_detected is False

    with pytest.raises(ValueError, match="Unsupported drive_type"):
        simulate_2d_trajectory_on_plant(params, t_s, x_cmd, y_cmd, drive_type="unknown_drive")


def test_spatial_stiffness_center_stiffer_than_corner() -> None:
    """CoreXY belt-span stiffness modulation is stiffest at bed center and ~2-6% softer at corners."""
    sx_c, sy_c = _spatial_stiffness_factors(0.15, 0.15, 0.0, 0.30, 0.0, 0.30)
    sx_e, sy_e = _spatial_stiffness_factors(0.0, 0.0, 0.0, 0.30, 0.0, 0.30)
    assert sx_c == pytest.approx(1.0)
    assert sy_c == pytest.approx(1.0)
    assert 0.94 <= sx_e <= 0.98
    assert 0.94 <= sy_e <= 0.98


def test_half_second_trajectory_is_fast() -> None:
    """A 0.5 s coupled 2D open-loop stepper run finishes well within interactive SIL budget."""
    params = PlantParams(name="SpeedBench", motors_per_belt=2)
    t_s = np.linspace(0.0, 0.50, 501)
    x_cmd, y_cmd = _smooth_s_curve_move(t_s, t0=0.05, dur=0.35, dx_mm=40.0, dy_mm=30.0)

    t0 = time.perf_counter()
    res = simulate_2d_open_loop_stepper_plant(params, t_s, x_cmd, y_cmd)
    elapsed_s = time.perf_counter() - t0

    assert not res.missed_step_detected
    # Generous CI-safe ceiling (locally typically ~5-15 ms)
    assert elapsed_s < 0.50

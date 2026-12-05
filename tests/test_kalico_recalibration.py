"""Kalico / FOC features, recalibrated against Kalico's own simulation results (2026-11-30).

Ground truth here is Kalico's shaper calibrator and firmware-in-the-loop simulator, not hardware:
nothing in this file is hardware-verified. The reference kernels and ratios come from Kalico
`klippy/extras/shaper_defs.py`, `klippy/extras/shaper_calibrate.py` and `README_AWD.md`
("Scoring the inverse-model smoothers", "Comparing machines").
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from printsim.cli import app
from printsim.engine import evaluate_printer
from printsim.fea.kalico_features import (
    IMU_ACTIVE_DAMPING_DELTA_ZETA,
    KALICO_FEATURE_STATUS,
    LPV_RESIDUAL_SPREAD_FRACTION,
    PIN_ROTOR_MOTOR_STIFFNESS_MULT,
    UNBUILT_KALICO_FEATURES,
    kalico_feature_status_payload,
)
from printsim.fea.klipper_shaper import (
    ADVANCED_SHAPER_NAMES,
    EI_SHAPER_VIB_TOL,
    FLATNESS_EI_SPLIT_RATIO,
    INVERSE_MODEL_FREQ_SPREAD,
    INVERSE_MODEL_L1_ACCEL_FACTOR,
    INVERSE_MODEL_SHAPER_NAMES,
    SHAPER_NAMES,
    _flatness_quadrature,
    calibrate_axis_shapers,
    estimate_shaper,
    find_shaper_max_accel,
    freq_spread_shifts,
    get_shaper_pulses,
)
from printsim.fea.mechatronics import DriveControlConfig, build_coupled_state_space
from printsim.fea.modal import (
    inverse_model_freq_spread_for_spec,
    inverse_model_robustness_derate,
    solve_modal_fea,
)
from printsim.geometry import build_assembly
from printsim.kinematics.solvers import analyze_kinematics
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

# Kalico `shaper_defs.py` conventional smoothers: polynomial coefficients in descending powers of
# tau = t / t_sm on [-1/2, 1/2], and the window t_sm * f.
_KALICO_SMOOTHERS: dict[str, tuple[list[float], float]] = {
    "smooth_zv": (
        [-118.4265334338076, 5.861885495127615, 29.52796003014231, -1.465471373781904, 0.01966833207740377],
        0.8025,
    ),
    "smooth_mzv": (
        [
            -1906.717580206364,
            125.8892756660212,
            698.0200035767849,
            -37.75923018121473,
            -62.18762409216703,
            1.57172781617736,
            1.713117990217123,
        ],
        0.95625,
    ),
    "smooth_ei": (
        [
            -1797.048868963208,
            120.5310596109878,
            669.6653197989012,
            -35.71975707450795,
            -62.49388325512682,
            1.396748042940248,
            1.848276903900512,
        ],
        1.06625,
    ),
    "smooth_zvd_ei": (
        [
            -18835.07746719777,
            1914.349309746547,
            8786.608981369287,
            -807.3061869131075,
            -1209.429748155012,
            96.48879052981883,
            43.1595785340444,
            -3.577268915175282,
            1.083220648523371,
        ],
        1.475,
    ),
}

# Kalico's calibrator at one frequency: suggested max accel relative to `smooth_mzv`.
_KALICO_ACCEL_VS_SMOOTH_MZV: dict[str, float] = {
    "smooth_zv": 1.26,
    "smooth_ei": 0.88,
    "smooth_zvd_ei": 0.57,
    "SMOOTH_FLATNESS": 1.32,
    "SMOOTH_FLATNESS_ZVD": 0.66,
    "SMOOTH_FLATNESS_EI": 0.64,
}


def _kalico_smoother_pulses(name: str, freq_hz: float, n_taps: int = 257) -> tuple[np.ndarray, np.ndarray]:
    coeffs, alpha = _KALICO_SMOOTHERS[name]
    tau, weights = _flatness_quadrature(n_taps)
    amps = np.polyval(coeffs, tau) * weights
    return amps / float(np.sum(amps)), (tau + 0.5) * alpha / freq_hz


def _proxy_2wd_foc(**kinematics: object) -> PrinterSpec:
    """The 2WD Monolith-style FOC build the recalibration was done on (not built yet)."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    spec.gantry.drive_mode = "2wd"
    spec.kinematics.drive_type = "foc_servo"
    # Recalibrated against Kalico's simulator with Klipper's pre-c339bb0c automatic pick (ZV here); the
    # default current-Klipper rule hands that ZV to MZV, which would move every "auto" baseline below.
    spec.kinematics.shaper_firmware = "klipper_legacy"
    for key, value in kinematics.items():
        setattr(spec.kinematics, key, value)
    return PrinterSpec.model_validate(spec.model_dump())


def _band_max(pulses: tuple[np.ndarray, np.ndarray], f_n: float, spread: float, zeta: float) -> float:
    freqs = np.linspace(f_n * (1.0 - spread), f_n * (1.0 + spread), 61)
    return float(np.max(estimate_shaper(pulses, freqs, test_damping_ratio=zeta)))


# ---------------------------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------------------------


def test_inverse_model_kernels_place_exact_zeros_and_match_kalico_overheads() -> None:
    """Zeros at the tuned frequency, unit sum, Kalico windows and motor-acceleration overheads."""
    assert set(INVERSE_MODEL_SHAPER_NAMES) <= set(ADVANCED_SHAPER_NAMES)
    assert not set(INVERSE_MODEL_SHAPER_NAMES) & set(SHAPER_NAMES)  # never auto-selected
    windows = {"SMOOTH_FLATNESS": 0.70, "SMOOTH_FLATNESS_ZVD": 1.18, "SMOOTH_FLATNESS_EI": 1.18}

    for f_n in (48.0, 75.0, 130.0):
        for zeta in (0.05, 0.10):
            for name, alpha in windows.items():
                amps, times = get_shaper_pulses(name, f_n, damping_ratio=zeta)
                assert float(np.sum(amps)) == pytest.approx(1.0, rel=1e-9)
                assert times[0] == pytest.approx(0.0, abs=1e-12)
                assert times[-1] == pytest.approx(alpha / f_n, rel=1e-9)

            # Single and double zero: exact cancellation at the tuned frequency
            for name in ("SMOOTH_FLATNESS", "SMOOTH_FLATNESS_ZVD"):
                pulses = get_shaper_pulses(name, f_n, damping_ratio=zeta)
                assert float(estimate_shaper(pulses, [f_n], test_damping_ratio=zeta)[0]) < 0.005

            # Double zero: the slope vanishes too, so +/-3% barely moves it (single zero: ~4-5%)
            zvd = get_shaper_pulses("SMOOTH_FLATNESS_ZVD", f_n, damping_ratio=zeta)
            flat = get_shaper_pulses("SMOOTH_FLATNESS", f_n, damping_ratio=zeta)
            assert _band_max(zvd, f_n, 0.03, zeta) < 0.004
            assert _band_max(flat, f_n, 0.03, zeta) > 0.03

            # Split zeros sit at f / 1.16 and f * 1.16
            ei = get_shaper_pulses("SMOOTH_FLATNESS_EI", f_n, damping_ratio=zeta)
            for f_zero in (f_n / FLATNESS_EI_SPLIT_RATIO, f_n * FLATNESS_EI_SPLIT_RATIO):
                assert float(estimate_shaper(ei, [f_zero], test_damping_ratio=zeta)[0]) < 0.005

    # Motor acceleration overhead = L1 norm of the kernel (Kalico: 1.169 / 1.127 / 1.087 at zeta 0.05)
    for name, factor in INVERSE_MODEL_L1_ACCEL_FACTOR.items():
        amps, _ = get_shaper_pulses(name, 100.0, damping_ratio=0.05)
        assert float(np.sum(np.abs(amps))) == pytest.approx(factor, rel=0.005)
    assert INVERSE_MODEL_L1_ACCEL_FACTOR["SMOOTH_FLATNESS"] > INVERSE_MODEL_L1_ACCEL_FACTOR["SMOOTH_FLATNESS_ZVD"]
    assert INVERSE_MODEL_L1_ACCEL_FACTOR["SMOOTH_FLATNESS_ZVD"] > INVERSE_MODEL_L1_ACCEL_FACTOR["SMOOTH_FLATNESS_EI"]


def test_robust_variants_hold_their_kalico_bands_and_single_zero_does_not() -> None:
    """Kalico design bands: double zero < 3% over +/-12.3%, split zeros < 4.5% over +/-20%."""
    for zeta in (0.05, 0.10):
        for f_n in (60.0, 100.0, 150.0):
            flat = get_shaper_pulses("SMOOTH_FLATNESS", f_n, damping_ratio=zeta)
            zvd = get_shaper_pulses("SMOOTH_FLATNESS_ZVD", f_n, damping_ratio=zeta)
            ei = get_shaper_pulses("SMOOTH_FLATNESS_EI", f_n, damping_ratio=zeta)
            assert _band_max(zvd, f_n, 0.123, zeta) < 0.03
            assert _band_max(ei, f_n, 0.20, zeta) < 0.045
            # ZV-class sensitivity: about 15% at the edge of the bed spread
            assert 0.12 < _band_max(flat, f_n, 0.123, zeta) < 0.20
            v_m10 = float(estimate_shaper(flat, [0.9 * f_n], test_damping_ratio=zeta)[0])
            assert 0.08 < v_m10 < 0.20


# ---------------------------------------------------------------------------------------------
# Scoring: every kernel on the motor side
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("freq_hz", [60.0, 100.0, 140.0])
def test_motor_side_scoring_reproduces_kalico_calibrator_ratios(freq_hz: float) -> None:
    """Max accel relative to Kalico's `smooth_mzv`, all kernels scored as sent to the motor.

    Kalico's calibrator: smooth_zv 1.26x, smooth_ei 0.88x, smooth_zvd_ei 0.57x, smooth_flatness
    1.32x, smooth_flatness_zvd 0.66x, smooth_flatness_ei 0.64x.
    """
    ref = find_shaper_max_accel(_kalico_smoother_pulses("smooth_mzv", freq_hz))
    for name, expected in _KALICO_ACCEL_VS_SMOOTH_MZV.items():
        pulses = (
            get_shaper_pulses(name, freq_hz, damping_ratio=0.05)
            if name in INVERSE_MODEL_SHAPER_NAMES
            else _kalico_smoother_pulses(name, freq_hz)
        )
        ratio = find_shaper_max_accel(pulses) / ref
        assert ratio == pytest.approx(expected, abs=0.02), f"{name} @ {freq_hz} Hz: {ratio:.3f}"


def test_fitted_inverse_model_accel_is_the_motor_kernel_smoothing_limit() -> None:
    """The calibration reports the motor-side kernel's limit, not the toolhead bell's."""
    f_test = 72.0
    graphs = {
        name: calibrate_axis_shapers("Y", f_test, shaper_choice=name.lower())
        for name in INVERSE_MODEL_SHAPER_NAMES
    }
    for name, graph in graphs.items():
        assert graph.recommended_shaper == name
        motor_kernel = get_shaper_pulses(name, graph.recommended_freq_hz)
        assert graph.recommended_max_accel_mm_s2 == find_shaper_max_accel(motor_kernel)

    g_zv = calibrate_axis_shapers("Y", f_test, shaper_choice="zv")
    g_mzv = calibrate_axis_shapers("Y", f_test, shaper_choice="mzv")
    flat = graphs["SMOOTH_FLATNESS"].recommended_max_accel_mm_s2
    # Single zero is a ZV-class kernel: no multiple of anything (it was 3.8x ZV on the bell)
    assert 0.85 * g_zv.recommended_max_accel_mm_s2 < flat < 1.10 * g_zv.recommended_max_accel_mm_s2
    # Robust kernels: about three quarters of MZV fitted over the default +/-5% bed spread, about two
    # thirds over +/-12.3% (a narrower spread lets the fit move their zeros up)
    for spread, hi in ((None, 0.85), (0.123, 0.75)):
        for name in ("SMOOTH_FLATNESS_ZVD", "SMOOTH_FLATNESS_EI"):
            graph = graphs[name] if spread is None else calibrate_axis_shapers(
                "Y", f_test, shaper_choice=name.lower(), inverse_model_freq_spread=spread
            )
            robust = graph.recommended_max_accel_mm_s2
            assert 0.55 * g_mzv.recommended_max_accel_mm_s2 < robust < hi * g_mzv.recommended_max_accel_mm_s2


def test_frequency_spread_scoring_only_touches_inverse_model_kernels() -> None:
    """Stock shapers are fitted at the measured peak alone; inverse-model kernels over the spread."""
    assert freq_spread_shifts(0.0) == (0.0,)
    assert freq_spread_shifts(0.1) == pytest.approx((-0.1, -0.05, 0.0, 0.05, 0.1))
    assert INVERSE_MODEL_FREQ_SPREAD == pytest.approx(0.05)  # Kalico's default (+/-12.3% until 2026-11-30)

    f_test = 80.0
    # A stock shaper ignores the spread argument entirely
    for name in ("zv", "mzv", "ei"):
        a = calibrate_axis_shapers("X", f_test, shaper_choice=name)
        b = calibrate_axis_shapers("X", f_test, shaper_choice=name, inverse_model_freq_spread=0.2)
        assert a.recommended_freq_hz == b.recommended_freq_hz
        assert a.recommended_max_accel_mm_s2 == b.recommended_max_accel_mm_s2

    # The spread stops the fit from pushing a wide-zero kernel to a higher frequency
    zvd_peak = calibrate_axis_shapers("X", f_test, shaper_choice="smooth_flatness_zvd", inverse_model_freq_spread=0.0)
    zvd_bed = calibrate_axis_shapers("X", f_test, shaper_choice="smooth_flatness_zvd")
    assert zvd_bed.recommended_freq_hz < zvd_peak.recommended_freq_hz
    assert zvd_bed.recommended_max_accel_mm_s2 < zvd_peak.recommended_max_accel_mm_s2


def test_robustness_derate_is_ringing_parity_with_the_five_percent_tolerance() -> None:
    f_n = 71.0
    # Over the default +/-5% bed spread single zero rings a little over tolerance and loses about a fifth
    derate, worst = inverse_model_robustness_derate("SMOOTH_FLATNESS", f_n, f_n, INVERSE_MODEL_FREQ_SPREAD)
    assert EI_SHAPER_VIB_TOL < worst < 0.08
    assert derate == pytest.approx(EI_SHAPER_VIB_TOL / worst, rel=1e-12)
    assert 0.70 < derate < 0.90
    # Over a +/-12.3% bed (Kalico's default until 2026-11-30) it loses about two thirds
    spread = 0.123
    derate, worst = inverse_model_robustness_derate("SMOOTH_FLATNESS", f_n, f_n, spread)
    assert 0.12 < worst < 0.20
    assert derate == pytest.approx(EI_SHAPER_VIB_TOL / worst, rel=1e-12)
    assert 0.25 < derate < 0.42  # was floored at 0.60

    # Monotonic: a smaller spread never derates more
    prev = derate
    for s in (0.09, 0.06, 0.03, spread * LPV_RESIDUAL_SPREAD_FRACTION):
        d, _ = inverse_model_robustness_derate("SMOOTH_FLATNESS", f_n, f_n, s)
        assert d >= prev - 1e-12
        prev = d
    assert prev == 1.0  # bed-map scheduling leaves under 5%

    for name in ("SMOOTH_FLATNESS_ZVD", "SMOOTH_FLATNESS_EI"):
        d, w = inverse_model_robustness_derate(name, f_n, f_n, spread)
        assert d == 1.0 and w <= EI_SHAPER_VIB_TOL


# ---------------------------------------------------------------------------------------------
# The 2WD FOC proxy build: before / after
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def proxy_accels() -> dict[str, float]:
    cases: dict[str, dict[str, object]] = {
        "baseline": {},
        "zv": {"input_shaper": "zv"},
        "mzv": {"input_shaper": "mzv"},
        "flat": {"input_shaper": "smooth_flatness"},
        "flat_lpv": {"input_shaper": "smooth_flatness", "lpv_workspace_scheduling": True},
        "zvd": {"input_shaper": "smooth_flatness_zvd"},
        "zvd_lpv": {"input_shaper": "smooth_flatness_zvd", "lpv_workspace_scheduling": True},
        "ei": {"input_shaper": "smooth_flatness_ei"},
        "pin": {"pin_rotor_ff": True},
        "mode": {"mode_space_torque_ff": True},
        "notch": {"notch_filter_hz": 80.0},
        "notch_at_peak": {"notch_filter_hz": 71.0},
        "imu": {"toolhead_imu_active_damping": True},
        "old_stack": {
            "input_shaper": "smooth_flatness",
            "lpv_workspace_scheduling": True,
            "pin_rotor_ff": True,
            "mode_space_torque_ff": True,
        },
        "robust_stack": {"input_shaper": "smooth_flatness_zvd"},
    }
    return {
        label: float(solve_modal_fea(build_assembly(_proxy_2wd_foc(**kin))).recommended_max_accel_mm_s2)
        for label, kin in cases.items()
    }


def test_proxy_flatness_no_longer_multiplies_recommended_accel(proxy_accels: dict[str, float]) -> None:
    base = proxy_accels["baseline"]
    # Before: 3.8x. Single zero is now derated over the bed spread: about three quarters of the pick
    # over the default +/-5% (it was under 0.45x over +/-12.3%).
    assert proxy_accels["flat"] < 0.80 * base
    # Bed-map scheduling (not built) can at best restore the kernel's at-peak, ZV-class score
    assert proxy_accels["flat_lpv"] == pytest.approx(proxy_accels["zv"], rel=0.10)
    # ...and no more: never above the ZV class. (The automatic pick was ZV-class until the graph
    # carried the unresolved upper mode on 2026-11-30; it is MZV now.)
    assert proxy_accels["flat_lpv"] < 1.10 * max(base, proxy_accels["zv"])
    # Robust kernels: about three quarters of MZV over the default +/-5% (two thirds over +/-12.3%),
    # below the baseline
    for key in ("zvd", "ei"):
        assert 0.55 * proxy_accels["mzv"] < proxy_accels[key] < 0.85 * proxy_accels["mzv"]
        assert proxy_accels[key] < base
    # LPV on a robust kernel is bounded by that kernel's own at-peak score, still under MZV
    assert proxy_accels["zvd"] <= proxy_accels["zvd_lpv"] < proxy_accels["mzv"]
    # Neither stack is a route to higher acceleration (the old one read 5.1x): the old stack stays
    # within a quarter of the ZV class it is built on
    assert proxy_accels["old_stack"] < 1.25 * max(base, proxy_accels["zv"])
    assert proxy_accels["robust_stack"] < base


def test_proxy_notch_imu_and_mode_space_do_not_move_recommended_accel(proxy_accels: dict[str, float]) -> None:
    base = proxy_accels["baseline"]
    for key in ("notch", "notch_at_peak", "imu", "mode"):
        assert proxy_accels[key] == base, key


def test_notch_is_a_loop_stability_device_that_costs_belt_damping_not_accel() -> None:
    base = _proxy_2wd_foc()
    asm = build_assembly(base)
    mod_base = solve_modal_fea(asm)
    assert mod_base.shaper_graph_y is not None
    f_notch = float(mod_base.shaper_graph_y.peak_freq_hz)

    notched = _proxy_2wd_foc(notch_filter_hz=f_notch, notch_depth_db=12.0, notch_q=1.75)
    mod_notched = solve_modal_fea(build_assembly(notched))
    assert mod_notched.shaper_graph_y is not None
    # The measured PSD is not carved (it used to drop to under 12% at the notch)
    assert np.array_equal(mod_notched.shaper_graph_y.raw_psd, mod_base.shaper_graph_y.raw_psd)
    assert mod_notched.shaper_y is not None and mod_base.shaper_y is not None
    assert mod_notched.shaper_y.recommended_shaper == mod_base.shaper_y.recommended_shaper
    assert mod_notched.shaper_y.max_accel_mm_s2 == mod_base.shaper_y.max_accel_mm_s2
    assert mod_notched.shaper_y.effective_freq_hz == mod_base.shaper_y.effective_freq_hz

    # Coupled model (M8): the notch is on the torque target inside the velocity loop, so it moves the
    # closed-loop poles. Kalico's firmware-in-the-loop simulator: belt-mode damping 0.13 -> 0.07
    # (about half), coupled mode about 7% lower. Here (2026-11-30): 74.4 Hz / 0.107 -> 63.5 Hz / 0.055.
    # Before the loop was closed explicitly the notch left the modes exactly unchanged.
    mdl_no = build_coupled_state_space(asm, mod_base, 0.5, 0.5, DriveControlConfig(drive_type="foc_servo"))
    mdl_notch = build_coupled_state_space(
        asm,
        mod_base,
        0.5,
        0.5,
        DriveControlConfig(drive_type="foc_servo", notch_filter_hz=f_notch, notch_depth_db=12.0, notch_q=1.75),
    )
    assert mdl_notch.state_dim == mdl_no.state_dim + 2 * mdl_notch.n_mot
    assert np.max(np.linalg.eigvals(mdl_notch.A).real) < 0.0
    assert 0.35 * mdl_no.coupled_damping_y < mdl_notch.coupled_damping_y < 0.75 * mdl_no.coupled_damping_y
    assert 0.80 * mdl_no.coupled_freq_y_hz < mdl_notch.coupled_freq_y_hz < mdl_no.coupled_freq_y_hz
    # Still no prefilter: DC gain 1 and the response well below the notch unchanged
    dc = -mdl_notch.C_noz @ np.linalg.solve(mdl_notch.A, mdl_notch.B)
    assert np.allclose(dc, np.eye(2), atol=1e-9)
    f_low = np.array([0.1 * f_notch])
    assert np.allclose(np.abs(mdl_notch.evaluate_frf(f_low)), np.abs(mdl_no.evaluate_frf(f_low)), rtol=0.02, atol=1e-6)

    rep = evaluate_printer(notched, panel_mesh_n=2)
    assert any("stability device" in d and "does not change the recommended acceleration" in d for d in rep.diagnostics)


def test_pin_rotor_stays_inside_the_motor_compliance_bound(proxy_accels: dict[str, float]) -> None:
    """Rotor recoil cancellation can at best remove the motor's share of the axis compliance."""
    assert 1.0 < PIN_ROTOR_MOTOR_STIFFNESS_MULT <= 2.0
    mod_off = solve_modal_fea(build_assembly(_proxy_2wd_foc()))
    mod_on = solve_modal_fea(build_assembly(_proxy_2wd_foc(pin_rotor_ff=True)))
    for axis in ("x", "y"):
        off = getattr(mod_off, f"shaper_{axis}")
        on = getattr(mod_on, f"shaper_{axis}")
        assert off is not None and on is not None
        motor_share = float(off.compliance_share_pct["motor"]) / 100.0
        assert 0.05 < motor_share < 0.40
        f_bound = off.effective_freq_hz / math.sqrt(1.0 - motor_share)
        assert off.effective_freq_hz < on.effective_freq_hz < f_bound
        # Half the motor compliance is credited (x2.0 stiffness), within a few percent
        f_half = off.effective_freq_hz / math.sqrt(1.0 - 0.5 * motor_share)
        assert on.effective_freq_hz == pytest.approx(f_half, rel=0.02)
        assert on.motor_freq_hz == pytest.approx(off.motor_freq_hz * math.sqrt(PIN_ROTOR_MOTOR_STIFFNESS_MULT), rel=1e-3)

    # Monolith-class Y axis: at most about +11% frequency and +23% acceleration
    gain = proxy_accels["pin"] / proxy_accels["baseline"]
    assert 1.0 < gain < 1.23

    for drive in ("closed_loop_stepper", "foc_servo"):
        asm = build_assembly(_proxy_2wd_foc())
        mdl_off = build_coupled_state_space(asm, mod_off, 0.5, 0.5, DriveControlConfig(drive_type=drive))
        mdl_on = build_coupled_state_space(
            asm, mod_off, 0.5, 0.5, DriveControlConfig(drive_type=drive, pin_rotor_ff=True)
        )
        assert mdl_on.k_em_per_motor_n_m == pytest.approx(
            PIN_ROTOR_MOTOR_STIFFNESS_MULT * mdl_off.k_em_per_motor_n_m, rel=1e-9
        )


def test_imu_damping_shows_on_the_graph_but_not_in_the_recommendation() -> None:
    mod_off = solve_modal_fea(build_assembly(_proxy_2wd_foc()))
    mod_on = solve_modal_fea(build_assembly(_proxy_2wd_foc(toolhead_imu_active_damping=True)))
    for axis in ("x", "y"):
        g_off = getattr(mod_off, f"shaper_graph_{axis}")
        g_on = getattr(mod_on, f"shaper_graph_{axis}")
        r_off = getattr(mod_off, f"shaper_{axis}")
        r_on = getattr(mod_on, f"shaper_{axis}")
        assert g_on.recommended_shaper == g_off.recommended_shaper
        assert g_on.recommended_freq_hz == g_off.recommended_freq_hz
        assert r_on.max_accel_mm_s2 == r_off.max_accel_mm_s2
        assert g_on.damping_ratio > g_off.damping_ratio + 0.7 * IMU_ACTIVE_DAMPING_DELTA_ZETA
        assert float(np.max(g_on.raw_psd)) < 0.5 * float(np.max(g_off.raw_psd))
        assert float(np.max(g_on.shaped_psd)) < float(np.max(g_off.shaped_psd))
    assert mod_on.recommended_max_accel_mm_s2 == mod_off.recommended_max_accel_mm_s2


def test_feature_status_labels_and_diagnostics() -> None:
    built = {key for key, info in KALICO_FEATURE_STATUS.items() if info["built"]}
    assert {
        "input_shaper:smooth_flatness",
        "input_shaper:smooth_flatness_zvd",
        "input_shaper:smooth_flatness_ei",
        "notch_filter_hz",
        "awd_sync_mode",
        "symmetric_feedforward",
        # Belt-stretch compensation inputs & Track 3 FOC FF features, built but not run on a board
        "foc_ff_source",
        "belt_freq_map",
        "smoother_window_belt_periods",
        "pin_rotor_ff",
        "mode_space_torque_ff",
    } == built
    assert set(UNBUILT_KALICO_FEATURES) == {
        "lpv_workspace_scheduling",
        "toolhead_imu_active_damping",
    }
    payload = kalico_feature_status_payload()
    assert {item["id"] for item in payload} == set(KALICO_FEATURE_STATUS)
    assert all(set(item) == {"id", "label", "built", "note"} for item in payload)

    # Unbuilt features are named as such; built Track 3 features (pin_rotor_ff, mode_space_torque_ff) are not
    rep = evaluate_printer(
        _proxy_2wd_foc(pin_rotor_ff=True, toolhead_imu_active_damping=True, lpv_workspace_scheduling=True),
        panel_mesh_n=2,
    )
    unbuilt_lines = [d for d in rep.diagnostics if d.startswith("Not built in the Kalico firmware")]
    assert len(unbuilt_lines) == 1
    for label in ("Toolhead IMU active damping", "Bed-map (LPV)"):
        assert label in unbuilt_lines[0]
    assert "Rotor recoil cancellation" not in unbuilt_lines[0]
    assert "Mode-space" not in unbuilt_lines[0]

    # FOC results say they depend on the position-loop bandwidth, and that on 2WD only the host
    # feedforward table exists (the MCU's built-in feedforward is for a leader/follower pair)
    bw_lines = [d for d in rep.diagnostics if "servo_pos_bw_hz" in d]
    assert len(bw_lines) == 1
    assert "25 Hz" in bw_lines[0] and "62,500" in bw_lines[0] and "24,500" in bw_lines[0]
    assert "built into the MCU is not available" in bw_lines[0] and "host_table" in bw_lines[0]

    awd = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    awd.kinematics.drive_type = "foc_servo"
    rep_awd = evaluate_printer(awd, panel_mesh_n=2)
    assert any("servo_pos_bw_hz" in d and "host_table" not in d for d in rep_awd.diagnostics)
    assert not any(d.startswith("Not built in the Kalico firmware") for d in rep_awd.diagnostics)

    # Open-loop builds get none of it
    stock = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    stock.kinematics.drive_type = "open_loop_stepper"
    rep_stock = evaluate_printer(stock, panel_mesh_n=2)
    assert not any("servo_pos_bw_hz" in d or "Kalico" in d for d in rep_stock.diagnostics)

    # Single zero without scheduling: says it is not robust and what to use instead
    rep_flat = evaluate_printer(_proxy_2wd_foc(input_shaper="smooth_flatness"), panel_mesh_n=2)
    assert any(
        "not robust" in d and "belt_freq_map" in d and "smooth_flatness_zvd" in d and "not built" in d
        for d in rep_flat.diagnostics
    )
    # Built belt_freq_map narrows single-zero SMOOTH_FLATNESS's spread monotonically (5% -> 4% -> 3% -> 1.5%)
    rep_flat_map4 = evaluate_printer(
        _proxy_2wd_foc(input_shaper="smooth_flatness", belt_freq_map=True, belt_freq_map_residual_spread_pct=4.0),
        panel_mesh_n=2,
    )
    rep_flat_map3 = evaluate_printer(
        _proxy_2wd_foc(input_shaper="smooth_flatness", belt_freq_map=True), panel_mesh_n=2
    )
    rep_flat_map15 = evaluate_printer(
        _proxy_2wd_foc(input_shaper="smooth_flatness", belt_freq_map=True, belt_freq_map_residual_spread_pct=1.5),
        panel_mesh_n=2,
    )
    assert any("belt-frequency map residual spread" in d for d in rep_flat_map4.diagnostics)
    assert not any("not robust" in d for d in rep_flat_map15.diagnostics)
    assert (
        rep_flat.modal_fea.recommended_max_accel_mm_s2
        < rep_flat_map4.modal_fea.recommended_max_accel_mm_s2
        < rep_flat_map3.modal_fea.recommended_max_accel_mm_s2
        < rep_flat_map15.modal_fea.recommended_max_accel_mm_s2
    )
    assert rep_flat_map3.modal_fea.recommended_max_accel_mm_s2 > rep_flat.modal_fea.recommended_max_accel_mm_s2 * 1.4

    rep_zvd = evaluate_printer(_proxy_2wd_foc(input_shaper="smooth_flatness_zvd"), panel_mesh_n=2)
    assert not any("not robust" in d for d in rep_zvd.diagnostics)
    assert any("does not raise acceleration" in d for d in rep_zvd.diagnostics)
    assert inverse_model_freq_spread_for_spec(_proxy_2wd_foc()) == pytest.approx(INVERSE_MODEL_FREQ_SPREAD)
    assert inverse_model_freq_spread_for_spec(_proxy_2wd_foc(lpv_workspace_scheduling=True)) == pytest.approx(
        INVERSE_MODEL_FREQ_SPREAD * LPV_RESIDUAL_SPREAD_FRACTION
    )
    assert inverse_model_freq_spread_for_spec(_proxy_2wd_foc(belt_freq_map=True)) == pytest.approx(0.03)
    assert inverse_model_freq_spread_for_spec(
        _proxy_2wd_foc(input_shaper="smooth_flatness", belt_freq_map=True, belt_freq_map_residual_spread_pct=5.0)
    ) == pytest.approx(0.05)
    # Fixed-kernel smooth_flatness_zvd / _ei cannot follow belt_freq_map
    assert inverse_model_freq_spread_for_spec(
        _proxy_2wd_foc(input_shaper="smooth_flatness_zvd", belt_freq_map=True)
    ) == pytest.approx(INVERSE_MODEL_FREQ_SPREAD)
    assert inverse_model_freq_spread_for_spec(
        _proxy_2wd_foc(input_shaper="smooth_flatness_ei", belt_freq_map=True)
    ) == pytest.approx(INVERSE_MODEL_FREQ_SPREAD)


def test_motor_overhead_factor_per_inverse_model_smoother() -> None:
    base = analyze_kinematics(build_assembly(_proxy_2wd_foc()))
    assert base.shaper_l1_accel_factor == pytest.approx(1.0)
    for shaper_id, factor in (
        ("smooth_flatness", 1.169),
        ("smooth_flatness_zvd", 1.127),
        ("smooth_flatness_ei", 1.087),
    ):
        kin = analyze_kinematics(build_assembly(_proxy_2wd_foc(input_shaper=shaper_id)))
        assert kin.shaper_l1_accel_factor == pytest.approx(factor)
        assert kin.motor_max_accel_mm_s2 == pytest.approx(base.motor_max_accel_mm_s2 / factor, rel=1e-6)
        assert kin.belt_max_accel_mm_s2 == pytest.approx(base.belt_max_accel_mm_s2 / factor, rel=1e-6)


# ---------------------------------------------------------------------------------------------
# Output contract with Kalico's simulator
# ---------------------------------------------------------------------------------------------


def test_evaluate_json_keeps_the_keys_kalico_simulator_reads(tmp_path: Path) -> None:
    """`scripts/sim_awd_corexy.py --machines` in Kalico reads these from `printsim evaluate --json`.

    Renaming or moving any of them breaks that tool (`run_printsim_evaluate` and
    `machine_from_printsim` there). Kalico writes the spec as a plain YAML dict with dotted-path
    overrides applied, so the spec-side keys are pinned too.
    """
    spec_dict = yaml.safe_load((EXAMPLES_DIR / "voron_monolith_awd.yaml").read_text())
    spec_dict.setdefault("gantry", {})["drive_mode"] = "2wd"
    spec_dict.setdefault("kinematics", {})["drive_type"] = "foc_servo"
    spec_file = tmp_path / "machine.yaml"
    spec_file.write_text(yaml.safe_dump(spec_dict, sort_keys=True))

    result = CliRunner().invoke(app, ["evaluate", str(spec_file), "--json"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout[result.stdout.find("{") :])

    masses = report["geometry"]["mass_summary"]
    for key in ("x_moving_mass_g", "y_moving_mass_g"):
        assert float(masses[key]) > 0.0
    assert masses["y_moving_mass_g"] > masses["x_moving_mass_g"]

    for axis in ("x", "y"):
        shaper = report["modal_fea"]["shaper_" + axis]
        for key in ("belt_freq_hz", "bracket_freq_hz", "structural_freq_hz", "effective_freq_hz", "max_accel_mm_s2"):
            assert isinstance(shaper[key], (int, float)) and shaper[key] > 0.0, key
        assert isinstance(shaper["recommended_shaper"], str) and shaper["recommended_shaper"]
        # Kalico's locked-rotor frequency: belt, bracket and structure in series, motor left out
        locked = 1.0 / math.sqrt(
            sum(1.0 / shaper[k] ** 2 for k in ("belt_freq_hz", "bracket_freq_hz", "structural_freq_hz"))
        )
        assert locked > shaper["effective_freq_hz"]
        zeta = report["modal_fea"]["shaper_graphs"][axis]["damping_ratio"]
        assert 0.0 < float(zeta) < 0.3

    kin = report["kinematics"]
    assert kin["drive_mode"] == "2wd"
    assert kin["xy_motor_count"] == 2
    assert float(kin["pulley_circumference_mm"]) == pytest.approx(40.0, rel=0.05)

    # Spec side: the motor fields and the drive type, as PrintSim serialises them
    dumped = PrinterSpec.model_validate(spec_dict).model_dump(mode="json")
    assert dumped["kinematics"]["drive_type"] == "foc_servo"
    motor = dumped["kinematics"]["xy_stepper"]
    for key in (
        "name",
        "holding_torque_nm",
        "rated_current_a",
        "run_current_a",
        "phase_resistance_ohm",
        "inductance_mh",
        "steps_per_rev",
        "rotor_inertia_kg_m2",
        "supply_voltage_v",
    ):
        assert key in motor, key

    # Features that are off must not change anything Kalico reads
    awd = dict(spec_dict)
    awd["gantry"] = dict(spec_dict["gantry"], drive_mode="awd")
    awd_file = tmp_path / "awd.yaml"
    awd_file.write_text(yaml.safe_dump(awd, sort_keys=True))
    awd_result = CliRunner().invoke(app, ["evaluate", str(awd_file), "--json"])
    assert awd_result.exit_code == 0, awd_result.output
    awd_report = json.loads(awd_result.stdout[awd_result.stdout.find("{") :])
    assert awd_report["kinematics"]["drive_mode"] == "awd"
    assert awd_report["kinematics"]["xy_motor_count"] == 4


def test_catalogs_and_confidence_audit_reflect_feature_status() -> None:
    from fastapi.testclient import TestClient

    from printsim.api.server import create_app
    from printsim.mcp_server import dispatch_tool
    from printsim.schema.overrides import build_model_confidence_audit
    from printsim.wasm_dispatch import build_catalog_payload

    new_ids = {"smooth_flatness", "smooth_flatness_zvd", "smooth_flatness_ei"}
    expected_features = {item["id"]: item["built"] for item in kalico_feature_status_payload()}

    cat_api = TestClient(create_app()).get("/api/catalog").json()
    assert new_ids <= {item["id"] for item in cat_api["input_shapers"]}
    assert {item["id"]: item["built"] for item in cat_api["kalico_features"]} == expected_features

    cat_mcp = dispatch_tool("list_catalog", {})
    assert new_ids <= set(cat_mcp["input_shapers"])
    assert {item["id"]: item["built"] for item in cat_mcp["kalico_features"]} == expected_features

    cat_wasm = build_catalog_payload()
    assert new_ids <= {item["id"] for item in cat_wasm["input_shapers"]}
    assert {item["id"]: item["built"] for item in cat_wasm["kalico_features"]} == expected_features

    def solver_entry(spec: PrinterSpec) -> dict:
        audit = build_model_confidence_audit(spec)
        return next(e for e in audit["entries"] if e["id"] == "shaper_and_solver")

    stock = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    assert solver_entry(stock)["trust_pct"] == 96
    foc = solver_entry(_proxy_2wd_foc())
    assert foc["trust_pct"] == 70 and "servo_pos_bw_hz" in foc["caveat"]
    zvd = solver_entry(_proxy_2wd_foc(input_shaper="smooth_flatness_zvd"))
    assert zvd["trust_pct"] == 60 and "simulation only" in zvd["caveat"]
    unbuilt = solver_entry(
        _proxy_2wd_foc(input_shaper="smooth_flatness_zvd", toolhead_imu_active_damping=True)
    )
    assert unbuilt["trust_pct"] == 40 and "Not built in the Kalico firmware" in unbuilt["caveat"]
    # An unbuilt switch left on an open-loop build does nothing and costs no trust
    open_loop = stock.model_copy(deep=True)
    open_loop.kinematics.toolhead_imu_active_damping = True
    assert solver_entry(open_loop)["trust_pct"] == 96

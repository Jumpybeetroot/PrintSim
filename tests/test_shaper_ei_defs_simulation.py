"""The printer is simulated with the EI / 2HUMP_EI / 3HUMP_EI its firmware runs (``shaper_ei_defs``).

Klipper replaced the closed-form EI family with damping-polynomial fits on 2025-09-22, so the same
shaper name at the same frequency is a different pulse train on current Klipper than on v0.13.0. The
shaper fits already build the right one; these tests pin that the code simulating the chosen shaper
(G-code ringing and corner smoothing, the ballbar corner, VFA ripple, the active-damping step response)
uses it too: ``auto`` follows ``shaper_firmware``, an explicit choice wins, and the two definitions give
different numbers.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea import InputShaperRecommendation, ModalResult, solve_modal_fea
from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    ShaperCandidate,
    calibrate_axis_shapers,
    compute_step_response,
    estimate_shaper,
    get_shaper_pulses,
    get_shaper_smoothing,
)
from printsim.fea.mechatronics import compute_vfa_speed_sweep
from printsim.fea.modal import AxisShaperGraph, _show_active_damping_on_graph
from printsim.gcode import simulate_gcode
from printsim.gcode.ballbar import simulate_time_domain_metrology
from printsim.geometry import build_assembly
from printsim.kinematics.solvers import KinematicsReport
from printsim.schema import PrinterSpec
from printsim.thermal.hotend import simulate_hotend_thermal

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

# (shaper_ei_defs, shaper_firmware) -> the definition the machine runs
_CASES: tuple[tuple[str, str, str], ...] = (
    ("closed_form", "klipper", "closed_form"),
    ("polynomial", "klipper", "polynomial"),
    ("auto", "klipper", "polynomial"),
    ("auto", "klipper_legacy", "closed_form"),
)


def _set_ei_defs(spec: PrinterSpec, ei_defs: str, firmware: str) -> None:
    # Neither field changes the assembly or its modes, so one build serves every case.
    spec.kinematics.shaper_ei_defs = ei_defs  # type: ignore[assignment]
    spec.kinematics.shaper_firmware = firmware  # type: ignore[assignment]


def _mock_modal_and_kinematics(spec: PrinterSpec, shaper: str, freq_hz: float, zeta: float):
    recs = [
        InputShaperRecommendation(ax, freq_hz, freq_hz, freq_hz, freq_hz, freq_hz, shaper, 8000.0, 0.2)
        for ax in ("X", "Y")
    ]
    freqs = np.linspace(5.0, 220.0, 108)
    psd = np.full_like(freqs, 100.0)
    cand = ShaperCandidate(shaper, freq_hz, 1.0, 0.05, 8000.0, 0.001, np.ones_like(freqs))
    graphs = [
        AxisShaperGraph(ax, freqs, psd, psd, freq_hz, zeta, shaper, freq_hz, 8000.0, [cand]) for ax in ("X", "Y")
    ]
    modal = ModalResult(
        fundamental_freq_hz=freq_hz,
        shaper_x=recs[0],
        shaper_y=recs[1],
        shaper_graph_x=graphs[0],
        shaper_graph_y=graphs[1],
        frame_damping_ratio=zeta,
    )
    kin = KinematicsReport(
        architecture=spec.architecture,
        build_volume_liters=27.0,
        frame_volume_liters=64.0,
        packaging_efficiency_pct=42.0,
        max_motor_rpm=500.0,
        available_torque_at_vmax_nm=0.4,
        required_torque_x_nm=0.1,
        required_torque_y_nm=0.1,
        torque_safety_margin=4.0,
        max_safe_accel_motor_mm_s2=100000.0,
        step_skip_risk=False,
        belt_peak_tension_n=35.0,
        belt_slip_risk=False,
        delta_workspace_valid=True,
        belt_max_accel_mm_s2=100000.0,
    )
    return modal, kin


def test_gcode_ringing_and_corner_smoothing_follow_shaper_ei_defs() -> None:
    """Corner ringing a/omega_n^2 * V_shaper and corner smoothing use the firmware's 3HUMP_EI."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    spec.kinematics.input_shaper = "3hump_ei"
    spec.kinematics.max_accel_mm_s2 = 10000.0
    spec.kinematics.max_velocity_mm_s = 300.0
    spec.kinematics.square_corner_velocity_mm_s = 5.0
    spec.gantry.belt.tension_mismatch_pct = 0.0  # no cross-axis term: the corner is the direct mode only
    asm = build_assembly(spec, panel_mesh_n=2)
    th = simulate_hotend_thermal(spec, filament_id="pla")
    f_n, zeta, accel_m_s2 = 50.0, 0.05, 10.0
    modal, kin = _mock_modal_and_kinematics(spec, "3HUMP_EI", f_n, zeta)
    gcode_90 = "\n".join(["G90", "M83", "G0 X50 Y50 F12000", "G1 X90 Y50 E1.5 F12000", "G1 X90 Y90 E1.5 F12000"])
    unshaped_um = accel_m_s2 / (2.0 * math.pi * f_n) ** 2 * 1e6  # a / omega_n^2 at the corner

    ringing: dict[tuple[str, str], float] = {}
    smoothing: dict[tuple[str, str], float] = {}
    for ei_defs, firmware, runs in _CASES:
        _set_ei_defs(asm.spec, ei_defs, firmware)
        vp = simulate_gcode(gcode_90, asm, modal, kin, th)
        pulses = get_shaper_pulses("3HUMP_EI", f_n, damping_ratio=DEFAULT_SHAPER_DAMPING_RATIO, ei_defs=runs)
        v_expected = float(estimate_shaper(pulses, [f_n], test_damping_ratio=zeta)[0])
        assert vp.segments[2].ringing_amplitude_um == pytest.approx(unshaped_um * v_expected, rel=1e-6)
        sm_expected_um = get_shaper_smoothing(pulses, accel=10000.0, scv=5.0) * 1e3
        assert vp.segments[2].corner_smoothing_um == pytest.approx(sm_expected_um, rel=1e-6)
        ringing[(ei_defs, firmware)] = vp.max_ringing_amplitude_um
        smoothing[(ei_defs, firmware)] = vp.max_corner_smoothing_um

    # The polynomial 3HUMP_EI leaves about twice the closed form's residual at its own frequency, and
    # smooths corners about 10 % more.
    assert ringing[("polynomial", "klipper")] > 1.5 * ringing[("closed_form", "klipper")]
    assert smoothing[("polynomial", "klipper")] > 1.05 * smoothing[("closed_form", "klipper")]
    assert ringing[("auto", "klipper")] == ringing[("polynomial", "klipper")]
    assert ringing[("auto", "klipper_legacy")] == ringing[("closed_form", "klipper")]


@pytest.fixture(scope="module")
def voron_modal() -> tuple[PrinterSpec, ModalResult]:
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")
    return spec, solve_modal_fea(build_assembly(spec))


def test_ballbar_corner_ringing_follows_shaper_ei_defs(voron_modal) -> None:
    """Benchmark A's 90-degree corner is shaped with the 3HUMP_EI the machine's firmware runs."""
    spec, modal = voron_modal
    asm = build_assembly(spec.model_copy(deep=True))
    out: dict[tuple[str, str], tuple[float, float]] = {}
    for ei_defs, firmware, _ in _CASES:
        _set_ei_defs(asm.spec, ei_defs, firmware)
        res = simulate_time_domain_metrology(asm, modal, shaper_name="3HUMP_EI", ballbar_speed_mm_s=120.0)
        assert res.shaper_used == "3HUMP_EI"
        out[(ei_defs, firmware)] = (res.ringing_peak_to_peak_um, res.shaper_path_smoothing_um)

    closed, poly = out[("closed_form", "klipper")], out[("polynomial", "klipper")]
    assert poly[0] != pytest.approx(closed[0], rel=0.02)  # residual ringing at the corner
    assert poly[1] > closed[1]  # the polynomial 3HUMP_EI is wider, so it rounds the corner more
    assert out[("auto", "klipper")] == poly
    assert out[("auto", "klipper_legacy")] == closed


def test_vfa_motor_ripple_follows_shaper_ei_defs(voron_modal) -> None:
    """Command-side EI attenuation of motor harmonics uses the firmware's EI; belt mesh is unshaped."""
    spec, modal = voron_modal
    asm = build_assembly(spec.model_copy(deep=True))
    out = {}
    for ei_defs, firmware, _ in _CASES:
        _set_ei_defs(asm.spec, ei_defs, firmware)
        out[(ei_defs, firmware)] = compute_vfa_speed_sweep(asm, modal, axis="X", shaper_name="EI", n_points=40)

    closed, poly = out[("closed_form", "klipper")], out[("polynomial", "klipper")]
    assert closed.shaper_used == poly.shaper_used == "EI"
    assert poly.belt_mesh_ripple_um == closed.belt_mesh_ripple_um
    diff = np.abs(np.asarray(poly.motor_elec_ripple_um) - np.asarray(closed.motor_elec_ripple_um))
    assert float(np.max(diff)) > 1e-3 * float(np.max(closed.motor_elec_ripple_um))
    assert out[("auto", "klipper")].motor_elec_ripple_um == poly.motor_elec_ripple_um
    assert out[("auto", "klipper_legacy")].motor_elec_ripple_um == closed.motor_elec_ripple_um


@pytest.mark.parametrize("ei_defs", ["closed_form", "polynomial", "polynomial_missing_comma"])
def test_active_damping_step_response_keeps_the_graphs_ei_defs(ei_defs: str) -> None:
    """Redrawing the graph with IMU active damping keeps the 3HUMP_EI definition it was fitted with."""
    graph = calibrate_axis_shapers(axis="X", primary_freq_hz=48.0, shaper_choice="3HUMP_EI", shaper_ei_defs=ei_defs)
    assert graph.shaper_ei_defs == ei_defs
    _show_active_damping_on_graph(graph, "X", 48.0, [], 0.05, 0.08, 0.05, DEFAULT_SHAPER_DAMPING_RATIO)

    def _step(defs: str) -> dict:
        return compute_step_response(
            freq_hz=graph.peak_freq_hz,
            damping_ratio=graph.damping_ratio,
            shaper_name="3HUMP_EI",
            shaper_freq_hz=graph.recommended_freq_hz,
            shaper_damping_ratio=DEFAULT_SHAPER_DAMPING_RATIO,
            shaper_ei_defs=defs,
        )

    assert graph.step_response == _step(ei_defs)
    other = "closed_form" if ei_defs != "closed_form" else "polynomial"
    assert graph.step_response["shaped"] != _step(other)["shaped"]

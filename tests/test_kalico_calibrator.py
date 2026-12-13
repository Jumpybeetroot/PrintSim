"""Tests for PrintSim Digital Twin Calibrator (`printsim calibrate-from-kalico`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.engine.kalico_calibrator import (
    calibrate_printer_from_kalico,
    detect_resonance_csv_psd_power,
    parse_kalico_resonance_csv,
    parse_kalico_ring_log,
    parse_tmc4671_iq_csv,
)
from printsim.schema.printer import PrinterSpec

_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"


def _sdof_mag_sq(freqs: np.ndarray, f0: float, zeta: float) -> np.ndarray:
    r = freqs / f0
    return 1.0 / ((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)


def _make_resonance_csv(
    axis: str,
    f1_hz: float,
    zeta1: float,
    *,
    psd_power: float = 2.0,
    f2_hz: float | None = None,
    zeta2: float = 0.04,
    share2: float = 0.0,
) -> str:
    freqs = np.linspace(15.0, 220.0, 411)
    r1 = freqs / f1_hz
    h1 = 1.0 / ((1.0 - r1 * r1) + 1j * (2.0 * zeta1 * r1))
    if f2_hz is not None and share2 > 0.0:
        r2 = freqs / f2_hz
        h2 = 1.0 / ((1.0 - r2 * r2) + 1j * (2.0 * zeta2 * r2))
        g_sq = np.abs((1.0 - share2) * h1 + share2 * h2) ** 2
    else:
        g_sq = np.abs(h1) ** 2

    psd = (freqs**psd_power) * g_sq * 1e4
    if psd_power == 1.0:
        header = f"freq,psd_x,psd_y,psd_z,psd_xyz,shapers:,zv({f1_hz:.1f}),mzv({f1_hz:.1f})"
    else:
        header = "freq,psd_x,psd_y,psd_z,psd_xyz"

    lines = [header]
    for f, p in zip(freqs, psd):
        px = p if axis.upper() == "X" else 0.02 * p
        py = p if axis.upper() == "Y" else 0.02 * p
        pz = 0.01 * p
        pxyz = px + py + pz
        if psd_power == 1.0:
            lines.append(f"{f:.2f},{px:.6e},{py:.6e},{pz:.6e},{pxyz:.6e},0,0.01,0.005")
        else:
            lines.append(f"{f:.2f},{px:.6e},{py:.6e},{pz:.6e},{pxyz:.6e}")
    return "\n".join(lines) + "\n"


def _make_iq_csv(
    spec: PrinterSpec,
    *,
    coulomb_n: float = 3.2,
    viscous_n_s_per_m: float = 1.8,
    rotor_inertia_kg_m2: float = 1.2e-5,
) -> str:
    belt = spec.gantry.belt
    r_p = (belt.pulley_teeth * belt.pitch_mm * 1e-3) / (2.0 * math.pi)
    kt = spec.kinematics.xy_stepper.holding_torque_nm / (
        spec.kinematics.xy_stepper.rated_current_a * math.sqrt(2.0)
    )
    n_mot = 4 if (spec.architecture == "corexy" and spec.gantry.drive_mode == "awd") else 2

    tau_c = (coulomb_n / n_mot) * r_p
    bv = (viscous_n_s_per_m / n_mot) * (r_p * r_p)

    # Moving mass reflection for X and Y
    m_x = spec.toolhead.total_mass_g * 1e-3 + 0.5 * spec.gantry.carriage_mass_g * 1e-3
    m_y = spec.toolhead.total_mass_g * 1e-3 + spec.gantry.carriage_mass_g * 1e-3 + 0.35
    j_tot_x = rotor_inertia_kg_m2 + (m_x * r_p * r_p) / n_mot
    j_tot_y = rotor_inertia_kg_m2 + (m_y * r_p * r_p) / n_mot

    lines = ["t,x,y,vx,vy,ax,ay,iq_meas_ma,iq_ff_ma,iq_resid_ma,motor_id"]
    dt = 0.005
    # Generate bidirectional sinusoidal + ramp motion along X, then along Y
    motor_signs = [("stepper_x", 1.0, 1.0), ("stepper_y", 1.0, -1.0)]
    for mid, sx, sy in motor_signs:
        t = 0.0
        bias_ma = 25.0 if mid == "stepper_x" else -18.0
        # 120 samples along X
        for k in range(120):
            phase = 2.0 * math.pi * 1.5 * t
            vx = 0.25 * math.sin(phase)  # m/s
            ax = 0.25 * (2.0 * math.pi * 1.5) * math.cos(phase)  # m/s^2
            if abs(vx) < 0.015:
                vx = 0.02 if vx >= 0 else -0.02
            omega = (sx * vx) / r_p
            alpha = (sx * ax) / r_p
            sgn = 1.0 if omega >= 0 else -1.0
            tau = tau_c * sgn + bv * omega + j_tot_x * alpha
            iq_ma = bias_ma + (tau / kt) * 1e3
            lines.append(
                f"{t:.4f},150.0,150.0,{vx * 1e3:.3f},0.0,{ax * 1e3:.3f},0.0,"
                f"{iq_ma:.3f},0.0,{iq_ma:.3f},{mid}"
            )
            t += dt
        # 120 samples along Y
        for k in range(120):
            phase = 2.0 * math.pi * 1.5 * (t - 0.6)
            vy = 0.22 * math.sin(phase)
            ay = 0.22 * (2.0 * math.pi * 1.5) * math.cos(phase)
            if abs(vy) < 0.015:
                vy = 0.02 if vy >= 0 else -0.02
            omega = (sy * vy) / r_p
            alpha = (sy * ay) / r_p
            sgn = 1.0 if omega >= 0 else -1.0
            tau = tau_c * sgn + bv * omega + j_tot_y * alpha
            iq_ma = bias_ma + (tau / kt) * 1e3
            lines.append(
                f"{t:.4f},150.0,150.0,0.0,{vy * 1e3:.3f},0.0,{ay * 1e3:.3f},"
                f"{iq_ma:.3f},0.0,{iq_ma:.3f},{mid}"
            )
            t += dt
    return "\n".join(lines) + "\n"


def test_resonance_csv_psd_power_invariance_and_secondary_mode() -> None:
    """Both psd_power=1 (SHAPER_CALIBRATE) and psd_power=2 (TEST_RESONANCES) recover f0, zeta, and f2."""
    csv_p1 = _make_resonance_csv("X", 96.0, 0.048, psd_power=1.0)
    csv_p2 = _make_resonance_csv("X", 96.0, 0.048, psd_power=2.0)

    assert detect_resonance_csv_psd_power(csv_p1) == 1.0
    assert detect_resonance_csv_psd_power(csv_p2) == 2.0

    r1 = parse_kalico_resonance_csv(csv_p1, "X")
    r2 = parse_kalico_resonance_csv(csv_p2, "X")

    assert r1.source_format == "shaper_calibrate_csv"
    assert r2.source_format == "test_resonances_csv"
    assert abs(r1.peak_freq_hz - 96.0) < 0.5
    assert abs(r2.peak_freq_hz - 96.0) < 0.5
    assert abs(r1.damping_ratio - 0.048) < 0.005
    assert abs(r2.damping_ratio - 0.048) < 0.005
    assert not r1.secondary_mode.found

    # Secondary rocking mode at 1.45 * f1 with 0.28 modal share
    csv_two = _make_resonance_csv(
        "Y", 82.0, 0.045, psd_power=2.0, f2_hz=119.0, zeta2=0.05, share2=0.28
    )
    r_two = parse_kalico_resonance_csv(csv_two, "Y")
    assert abs(r_two.peak_freq_hz - 82.0) < 1.0
    assert r_two.secondary_mode.found is True
    assert r_two.secondary_mode.freq_hz is not None
    assert abs(r_two.secondary_mode.freq_hz - 119.0) < 2.0
    assert r_two.secondary_mode.share_ratio is not None
    assert abs(r_two.secondary_mode.share_ratio - 0.28) < 0.08


def test_parse_ring_log_json_and_console_formats() -> None:
    """Both JSON and Kalico console log formats parse bed grids, spread, and stretch ratios."""
    console_log = """
X axis at X30 Y30: belt frequency 126.00 Hz (was 120.00), damping ratio 0.046. Belt-mode ringing 40.0 um before, 2.2 um left
X axis at X150 Y150: belt frequency 118.00 Hz (was 120.00), damping ratio 0.050. Belt-mode ringing 38.0 um before, 1.9 um left
Corner ring test on Y with smooth_flatness, belt frequency about 95.0 Hz
  accel 10000, speed 300: ringing 8.5 um at 94.2 Hz, damping ratio 0.055 (31% of the 27 um belt stretch)
[belt_frequency_map]
x_points: 30, 150, 270
y_points: 30, 150, 270
freq_x: 126.0, 122.0, 126.2,
        121.0, 118.0, 121.2,
        125.8, 121.8, 126.0
freq_y: 99.0, 101.0, 99.2,
        94.0,  96.0, 94.2,
        98.8, 100.8, 99.0
"""
    r_log = parse_kalico_ring_log(console_log)
    assert r_log.source_format == "console_log"
    assert r_log.x_points_mm == [30.0, 150.0, 270.0]
    assert len(r_log.freq_x_grid_hz) == 3
    assert r_log.center_freq_x_hz == pytest.approx(118.0, abs=0.1)
    assert r_log.center_freq_y_hz == pytest.approx(96.0, abs=0.1)
    assert r_log.bed_spread_x_pct is not None and r_log.bed_spread_x_pct > 2.5
    assert r_log.nulling_stretch_ratio_x is not None
    assert r_log.ringing_before_x_um == pytest.approx(39.0, abs=0.2)
    assert r_log.ringing_after_x_um == pytest.approx(2.05, abs=0.2)

    json_payload = json.dumps(
        {
            "x_points_mm": [30, 150, 270],
            "y_points_mm": [30, 150, 270],
            "freq_x_hz": [126.0, 122.0, 126.0, 121.0, 118.0, 121.0, 126.0, 122.0, 126.0],
            "freq_y_hz": [99.0, 101.0, 99.0, 94.0, 96.0, 94.0, 99.0, 101.0, 99.0],
            "nulling_stretch_ratio_x": 0.945,
            "nulling_stretch_ratio_y": 1.032,
        }
    )
    r_json = parse_kalico_ring_log(json_payload)
    assert r_json.source_format == "json"
    assert r_json.center_freq_x_hz == pytest.approx(118.0, abs=0.1)
    assert r_json.nulling_stretch_ratio_x == pytest.approx(0.945, abs=1e-4)
    assert r_json.nulling_stretch_ratio_y == pytest.approx(1.032, abs=1e-4)


def test_parse_tmc4671_iq_csv_system_id() -> None:
    """Iq logger OLS system-ID accurately recovers Coulomb friction, viscous drag, and rotor inertia."""
    spec = PrinterSpec.from_yaml(_EXAMPLES_DIR / "corexy_awd_300.yaml")
    iq_csv = _make_iq_csv(
        spec,
        coulomb_n=3.6,
        viscous_n_s_per_m=2.1,
        rotor_inertia_kg_m2=1.25e-5,
    )
    reading = parse_tmc4671_iq_csv(iq_csv, spec)
    assert "X" in reading.axes and "Y" in reading.axes
    assert reading.mean_coulomb_friction_n == pytest.approx(3.6, rel=0.05)
    assert reading.mean_viscous_damping_n_s_per_m == pytest.approx(2.1, rel=0.05)
    assert reading.effective_rotor_inertia_kg_m2 is not None
    assert reading.effective_rotor_inertia_kg_m2 == pytest.approx(1.25e-5, rel=0.08)
    assert reading.axes["X"].r_squared_ratio > 0.98


def test_end_to_end_calibration_and_cli(tmp_path: Path) -> None:
    """End-to-end calibration reduces frequency error and CLI writes YAML, Kalico cfg, and Markdown."""
    spec_path = _EXAMPLES_DIR / "corexy_awd_300.yaml"
    spec = PrinterSpec.from_yaml(spec_path)

    # Shift synthetic measured resonances upward by ~12% + higher damping + secondary rocking mode
    res_x_csv = _make_resonance_csv("X", 118.0, 0.068, psd_power=1.0)
    res_y_csv = _make_resonance_csv(
        "Y", 94.0, 0.065, psd_power=2.0, f2_hz=138.0, zeta2=0.05, share2=0.25
    )
    ring_json = json.dumps(
        {
            "x_points_mm": [30, 150, 270],
            "y_points_mm": [30, 150, 270],
            "freq_x_hz": [124.0, 121.0, 124.0, 120.0, 118.0, 120.0, 124.0, 121.0, 124.0],
            "freq_y_hz": [98.0, 100.0, 98.0, 93.0, 94.0, 93.0, 98.0, 100.0, 98.0],
        }
    )
    iq_csv = _make_iq_csv(spec, coulomb_n=3.4, viscous_n_s_per_m=1.5, rotor_inertia_kg_m2=1.1e-5)

    # Direct Python API check
    report = calibrate_printer_from_kalico(
        spec,
        res_x_csv=res_x_csv,
        res_y_csv=res_y_csv,
        ring_log_text=ring_json,
        iq_csv_text=iq_csv,
    )
    assert report.baseline_mean_abs_freq_error_pct is not None
    assert report.calibrated_mean_abs_freq_error_pct is not None
    assert report.calibrated_mean_abs_freq_error_pct < report.baseline_mean_abs_freq_error_pct
    assert len(report.changes) >= 2
    assert any("secondary rocking mode" in note.lower() for note in report.compliance_notes)
    assert "[input_shaper]" in report.kalico_cfg_snippet
    assert "[belt_frequency_map]" in report.kalico_cfg_snippet
    assert "[tmc4671_sync stepper_x]" in report.kalico_cfg_snippet

    # Verify explicit unit suffixes in serialized JSON
    payload = report.to_dict()
    assert "baseline_fundamental_freq_hz" in payload
    assert "calibrated_fundamental_freq_hz" in payload
    assert "coulomb_current_ma" in payload["iq_trace"]["axes"]["X"]
    assert "coulomb_torque_n_m" in payload["iq_trace"]["axes"]["X"]

    # CLI check with all output flags + --json
    res_x_file = tmp_path / "res_x.csv"
    res_y_file = tmp_path / "res_y.csv"
    ring_file = tmp_path / "ring.json"
    iq_file = tmp_path / "iq.csv"
    out_spec_file = tmp_path / "calibrated.yaml"
    out_cfg_file = tmp_path / "kalico_override.cfg"
    out_md_file = tmp_path / "report.md"

    res_x_file.write_text(res_x_csv, encoding="utf-8")
    res_y_file.write_text(res_y_csv, encoding="utf-8")
    ring_file.write_text(ring_json, encoding="utf-8")
    iq_file.write_text(iq_csv, encoding="utf-8")

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "calibrate-from-kalico",
            str(spec_path),
            "--res-x",
            str(res_x_file),
            "--res-y",
            str(res_y_file),
            "--ring-log",
            str(ring_file),
            "--iq-log",
            str(iq_file),
            "--out-spec",
            str(out_spec_file),
            "--out-kalico-cfg",
            str(out_cfg_file),
            "--report",
            str(out_md_file),
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    parsed_stdout = json.loads(res.stdout)
    assert parsed_stdout["printer_name"] == spec.name
    assert out_spec_file.exists()
    assert out_cfg_file.exists()
    assert out_md_file.exists()

    # Reload calibrated YAML via PrinterSpec to guarantee schema validity
    reloaded = PrinterSpec.from_yaml(out_spec_file)
    assert reloaded.kinematics.belt_freq_map is True
    assert "[input_shaper]" in out_cfg_file.read_text(encoding="utf-8")
    assert "# PrintSim Digital Twin Calibration Report" in out_md_file.read_text(encoding="utf-8")


def test_cli_requires_at_least_one_telemetry_input() -> None:
    spec_path = _EXAMPLES_DIR / "corexy_awd_300.yaml"
    runner = CliRunner()
    res = runner.invoke(app, ["calibrate-from-kalico", str(spec_path)])
    assert res.exit_code != 0


def test_kalico_calibrator_does_not_eagerly_import_scipy() -> None:
    """Module must remain Pyodide WASM safe without top-level scipy imports."""
    src = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "printsim"
        / "engine"
        / "kalico_calibrator.py"
    ).read_text(encoding="utf-8")
    for line in src.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("import scipy")
        assert not stripped.startswith("from scipy")
    assert "printsim.engine.kalico_calibrator" in sys.modules


def test_constant_current_on_one_way_travel_cannot_calibrate_drag() -> None:
    spec = PrinterSpec.from_yaml(_EXAMPLES_DIR / "corexy_awd_300.yaml")
    data = "t,x,y,vx,vy,iq_meas_ma,iq_ff_ma,iq_resid_ma,motor_id\n"
    data += "".join(f"{i * .01},{i},0,100,0,350,0,350,stepper_x\n" for i in range(30))
    report = calibrate_printer_from_kalico(spec, iq_csv_text=data)
    reading = report.iq_trace
    assert reading.axes["X"].r_squared_ratio == 0
    assert reading.axes["X"].insufficient_evidence
    assert reading.mean_coulomb_friction_n is None
    assert reading.effective_rotor_inertia_kg_m2 is None
    assert reading.recommended_ff_accel_ma_per_m_s2 is None
    assert not report.changes
    assert any("insufficient evidence" in note for note in report.compliance_notes)
    json.dumps(report.to_dict(), allow_nan=False)


@pytest.mark.parametrize("case", ["rank", "noise", "constant_speed", "constant_accel"])
def test_unidentifiable_excitation_cannot_supply_overrides(case: str) -> None:
    spec = PrinterSpec.from_yaml(_EXAMPLES_DIR / "corexy_awd_300.yaml")
    data = "t,vx,vy,ax,ay,iq_meas_ma,motor_id\n"
    rng = np.random.default_rng(1701)
    for index in range(100):
        v = 150 if case == "constant_speed" else 50 + index
        v *= (-1) ** index
        a = v * 20 if case == "rank" else (0 if case == "constant_accel" else rng.uniform(-500, 500))
        data += f"{index * .01},{v},0,{a},0,{rng.normal(0, 30)},stepper_x\n"
    fit = parse_tmc4671_iq_csv(data, spec)
    assert fit.axes["X"].insufficient_evidence
    assert fit.mean_coulomb_friction_n is None
    assert fit.recommended_ff_accel_ma_per_m_s2 is None


def test_a_good_fit_cannot_resolve_friction_below_the_noise_floor() -> None:
    spec = PrinterSpec.from_yaml(_EXAMPLES_DIR / "corexy_awd_300.yaml")
    rng = np.random.default_rng(17)
    data = "t,vx,vy,ax,ay,iq_meas_ma,motor_id\n"
    for index in range(100):
        v = (50 + index) * (-1) ** index
        a = rng.uniform(-10000, 10000)
        # Current contains an inertial response and noise but no Coulomb drag.
        data += f"{index * .01},{v},0,{a},0,{0.1 * a + rng.normal(0, 2)},stepper_x\n"
    fit = parse_tmc4671_iq_csv(data, spec)
    assert fit.axes["X"].r_squared_ratio > .99
    assert fit.mean_coulomb_friction_n is None
    assert fit.recommended_ff_accel_ma_per_m_s2 is not None

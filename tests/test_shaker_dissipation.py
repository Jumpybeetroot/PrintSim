"""Direct carriage damping acts on both shaker stroke and spectral width."""

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea import modal
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec


def test_umbilical_loss_participates_once_in_coulomb_balance(monkeypatch):
    """Vary only the viscous loss, keeping mass, stiffness and friction fixed.

    For a fixed friction-to-excitation ratio beta, a loss increment dz raises
    the resonant stroke-equivalent damping by dz/(1-beta). The spectral
    broadening follows the distinct half-power law, with no added fit.
    """
    spec = PrinterSpec.from_yaml(Path(__file__).parents[1] / "examples/corexy_voron_style.yaml")
    spec.kinematics.shaper_accel_per_hz_mm_s2 = 100.0
    spec.toolhead.umbilical_type = "water_cooled"
    spec.toolhead.umbilical_whip_stiffness_n_per_m = 0.0
    observed = []
    solve = modal.solve_nonlinear_belt_shaker_response

    def capture(drive, **kwargs):
        observed.append(drive.zeta_car)
        return solve(drive, **kwargs)

    monkeypatch.setattr(modal, "solve_nonlinear_belt_shaker_response", capture)
    losses = []
    for whip in (0.0, 0.009):
        spec.toolhead.umbilical_whip_damping_ratio = whip
        asm = build_assembly(spec)
        kb, km, kbr, kd, mass = modal._drive_axis_stiffness_n_per_m(asm, "X")
        freq_hz = math.sqrt(kd / mass) / (2.0 * math.pi)
        rec, _ = modal._recommend_shaper(
            "X", 200.0, 100.0, 100.0, 100.0, freq_hz, 0.0, mass,
            kb, km, kbr, kd, 5000.0, "auto", assembly=asm, fast_diagnostic=True,
        )
        losses.append(rec.damping_breakdown["components"])

    friction_n, _ = modal.axis_guideway_friction_n(asm, "X")
    beta = friction_n / (mass * 0.1 * freq_hz)
    assert 0.0 < beta < 0.9
    dz = 0.009 * min(1.0, 0.45 / mass)
    assert observed[1] - observed[0] == pytest.approx(dz / (1 - beta))
    factor = math.sqrt(1 + (4 - 2 * math.sqrt(2)) * beta / (1 - beta))
    delta = sum(losses[1][k] - losses[0][k] for k in ("friction", "umbilical"))
    # Components are individually rounded to five decimal places.
    assert delta == pytest.approx(dz * factor, abs=1.5e-5)


def test_explicit_rail_force_replaces_only_the_coulomb_width(monkeypatch):
    from printsim.engine import evaluator
    from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC
    from printsim.sil.plant import PlantParams

    spec = PrinterSpec.from_yaml(RESOURCE_ROOT / SIL_REFERENCE_SPEC)
    report = evaluator.evaluate_printer(spec)
    monkeypatch.setattr(evaluator, "evaluate_printer", lambda spec: report)
    equivalent = PlantParams.from_printer_spec(spec)
    explicit = PlantParams.from_printer_spec(spec, explicit_rail_friction=True)
    assert explicit.rail_friction_n == equivalent.rail_friction_n > 0
    for axis in ("x", "y"):
        rec = getattr(report.modal_fea, f"shaper_{axis}")
        losses = rec.damping_breakdown["components"]
        full = getattr(equivalent, f"zeta_{axis}")
        residual = getattr(explicit, f"zeta_{axis}")
        assert full == rec.damping_ratio
        assert 0 < residual < full < 0.25
        assert losses["viscous_drag"] > 0
        assert full - residual == pytest.approx(losses["friction"], abs=5e-6)


def test_raw_adxl_recovers_known_damping_at_nonstandard_sample_rate():
    """A 1 Hz/s acceleration sweep through a base-excited 36 Hz SDOF with ζ = 0.05."""
    from scipy.signal import cont2discrete, lfilter, ss2tf

    from printsim.fea.adxl_calibration import _build_axis_result_from_context, _prepare_measured_axis

    fs = 1200
    t = np.arange(40 * fs) / fs
    omega = 2 * np.pi * 36.0
    zeta = 0.05
    a = np.array([[0.0, 1.0], [-omega**2, -2 * zeta * omega]])
    b = np.array([[0.0], [-1.0]])
    c = a[1:2]
    d = np.zeros((1, 1))
    num, den = ss2tf(*cont2discrete((a, b, c, d), 1 / fs)[:4])
    command = (16 + t) * np.sin(2 * np.pi * (16 * t + 0.5 * t**2))
    response = lfilter(num[0], den, command)
    spec = PrinterSpec.from_yaml(Path(__file__).parents[1] / "examples/corexy_voron_style.yaml")

    def import_trace(count):
        csv = "time,accel_x\n" + "\n".join(f"{ti},{y}" for ti, y in zip(t[:count], response[:count]))
        ctx = _prepare_measured_axis(spec, "X", csv, 200.0)
        result, _ = _build_axis_result_from_context(spec, ctx, ctx.meas_graph, 200.0)
        return ctx, result

    ctx, result = import_trace(len(t))
    assert ctx.fit_psd.sample_rate_hz == pytest.approx(fs)
    assert np.diff(ctx.meas_freqs_band) == pytest.approx(fs / 1024)
    assert result.measured_damping_ratio > zeta
    assert result.measured_damping_ratio_true == pytest.approx(zeta, abs=0.001)
    # Too short for a full Klipper segment. Keep the spectrum, withhold inversion.
    _, short = import_trace(600)
    assert short.measured_damping_ratio_true is None

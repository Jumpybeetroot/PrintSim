"""Analytical, monotonic, and full-assembly tests for tension-dependent belt damping (Audit B-25)
and quadrature non-double-counting of the unresolved upper mode in synthesized shaper PSDs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea.belt_micromechanics import (
    _costello_parameters,
    belt_cord_tension_loss_factor,
    cord_crimp_energy_fraction,
    cord_crimp_factor_micromechanics,
    get_cord_micromechanics_spec,
)
from printsim.fea.klipper_shaper import (
    UNRESOLVED_UPPER_MODE_HEIGHT,
    UNRESOLVED_UPPER_MODE_RATIO,
    _mobility_psd,
    _secondary_mode_psd_weight,
    calibrate_axis_shapers,
    effective_unresolved_upper_mode_height,
    synthesize_axis_psd,
)
from printsim.fea.modal import solve_modal_fea
from printsim.fea.modal_damping import (
    LOSS_FACTOR_TABLE,
    belt_cord_loss_factor,
    belt_damping_breakdown,
)
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


# ---------------------------------------------------------------------------
# 1. Closed-form Costello crimp energy fraction & MSE cord loss factor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("profile_family", "width_mm", "core"),
    [
        ("2gt", 6.0, "fiberglass"),
        ("2gt", 9.0, "fiberglass"),
        ("2gt", 6.0, "aramid"),
        ("3gt", 9.0, "fiberglass"),
        ("at3", 10.0, "steel"),
    ],
)
def test_crimp_energy_fraction_matches_costello_closed_form(
    profile_family: str, width_mm: float, core: str
) -> None:
    """f_crimp(T) = beta_0 * exp(-lam * T) / (1 + beta_0 * exp(-lam * T)) = 1 - EA_tan / EA_inf."""
    cspec = get_cord_micromechanics_spec(profile_family, core=core)
    n_c = cspec.n_cords_for_width(width_mm)
    _, beta_0, lam = _costello_parameters(
        n_cords=n_c,
        filament_modulus_pa=cspec.filament_modulus_pa,
        filament_area_m2=cspec.filament_area_m2,
        helix_angle_rad=cspec.helix_angle_rad,
        helix_radius_m=cspec.helix_radius_m,
        matrix_modulus_pa=cspec.e_matrix_25c_pa,
        core_transverse_stiffness_pa=cspec.core_transverse_stiffness_pa,
        matrix_confinement_factor=cspec.matrix_confinement_factor,
        radial_compaction_clearance_m=cspec.radial_compaction_clearance_m,
    )

    for tension_n in (0.0, 5.0, 9.0, 18.0, 56.0, 200.0):
        f_cr = cord_crimp_energy_fraction(
            tension_n, profile_family=profile_family, width_mm=width_mm, core=core
        )
        expected = (beta_0 * math.exp(-lam * tension_n)) / (1.0 + beta_0 * math.exp(-lam * tension_n))
        assert f_cr == pytest.approx(expected, rel=1e-12, abs=1e-15)
        f_fil = cord_crimp_factor_micromechanics(
            tension_n, profile_family=profile_family, width_mm=width_mm, core=core
        )
        assert f_cr + f_fil == pytest.approx(1.0, abs=1e-12)

    # Zero-tension upper bound and high-tension asymptote
    f0 = cord_crimp_energy_fraction(0.0, profile_family=profile_family, width_mm=width_mm, core=core)
    assert f0 == pytest.approx(beta_0 / (1.0 + beta_0), rel=1e-12)
    f_inf = cord_crimp_energy_fraction(5000.0, profile_family=profile_family, width_mm=width_mm, core=core)
    assert f_inf == pytest.approx(0.0, abs=1e-12)


def test_belt_cord_tension_loss_factor_exact_mse_and_derivative() -> None:
    """Closed-form series MSE blend and exact analytical derivative d(eta)/dT < 0."""
    eta_taut, eta_crimp = 0.065, 0.280
    cspec = get_cord_micromechanics_spec("2gt", core="fiberglass")
    n_c = cspec.n_cords_for_width(6.0)
    _, _, lam = _costello_parameters(
        n_cords=n_c,
        filament_modulus_pa=cspec.filament_modulus_pa,
        filament_area_m2=cspec.filament_area_m2,
        helix_angle_rad=cspec.helix_angle_rad,
        helix_radius_m=cspec.helix_radius_m,
        matrix_modulus_pa=cspec.e_matrix_25c_pa,
        core_transverse_stiffness_pa=cspec.core_transverse_stiffness_pa,
        matrix_confinement_factor=cspec.matrix_confinement_factor,
        radial_compaction_clearance_m=cspec.radial_compaction_clearance_m,
    )

    t0 = 10.0
    dt = 1e-4
    eta_m = belt_cord_tension_loss_factor(t0 - dt, eta_taut=eta_taut, eta_crimp=eta_crimp)
    eta_0 = belt_cord_tension_loss_factor(t0, eta_taut=eta_taut, eta_crimp=eta_crimp)
    eta_p = belt_cord_tension_loss_factor(t0 + dt, eta_taut=eta_taut, eta_crimp=eta_crimp)
    f_cr = cord_crimp_energy_fraction(t0)

    # Exact MSE blend
    assert eta_0 == pytest.approx((1.0 - f_cr) * eta_taut + f_cr * eta_crimp, rel=1e-12)
    # Exact analytical derivative: d(eta)/dT = -(eta_crimp - eta_taut) * lam * f_crimp * (1 - f_crimp)
    d_fd = (eta_p - eta_m) / (2.0 * dt)
    d_exact = -(eta_crimp - eta_taut) * lam * f_cr * (1.0 - f_cr)
    assert d_fd == pytest.approx(d_exact, rel=1e-6)
    assert d_exact < 0.0

    # Degenerate equal-endpoint limit: constant across tension
    for t in (0.0, 9.0, 60.0):
        assert belt_cord_tension_loss_factor(t, eta_taut=0.10, eta_crimp=0.10) == pytest.approx(0.10, rel=1e-12)

    # Validation
    with pytest.raises(ValueError, match="non-negative"):
        belt_cord_tension_loss_factor(10.0, eta_taut=-0.01, eta_crimp=0.25)
    with pytest.raises(ValueError, match="non-negative"):
        belt_cord_tension_loss_factor(10.0, eta_taut=0.05, eta_crimp=-0.1)


@pytest.mark.parametrize(
    ("profile_family", "width_mm", "core"),
    [
        ("2gt", 6.0, "fiberglass"),
        ("2gt", 9.0, "fiberglass"),
        ("2gt", 6.0, "aramid"),
        ("3gt", 9.0, "fiberglass"),
        ("at3", 10.0, "steel"),
    ],
)
def test_cord_loss_factor_decreases_monotonically_with_tension(
    profile_family: str, width_mm: float, core: str
) -> None:
    """Low tension widens peaks; high tension sharpens monotonically toward eta_taut."""
    lf = LOSS_FACTOR_TABLE[f"belt_cord_{core}"]
    assert lf.eta_taut is not None and lf.eta_crimp is not None
    tensions = (2.0, 5.0, 6.2, 9.0, 18.0, 36.0, 56.0, 90.0, 200.0)
    etas = [
        belt_cord_loss_factor(
            f"belt_cord_{core}",
            25.0,
            tension_n=t,
            profile_family=profile_family,
            width_mm=width_mm,
            core=core,
        )
        for t in tensions
    ]
    for a, b in zip(etas, etas[1:]):
        assert a > b, f"{profile_family} {width_mm}mm {core}: expected strictly decreasing, got {etas}"
    assert etas[-1] == pytest.approx(lf.eta_taut, rel=0.03)
    assert etas[0] > 1.4 * etas[-1]


def test_width_and_thermal_scaling_follow_tension_per_cord_physics() -> None:
    """Wider belts carry more cords so they need proportionally more tension to pull out crimp,
    and matrix thermal softening lowers radial confinement so crimp energy share increases."""
    eta_6 = belt_cord_tension_loss_factor(18.0, eta_taut=0.065, eta_crimp=0.28, width_mm=6.0)
    eta_9 = belt_cord_tension_loss_factor(18.0, eta_taut=0.065, eta_crimp=0.28, width_mm=9.0)
    assert eta_9 > eta_6

    # Equal tension per cord yields identical crimp fraction and loss factor
    cspec = get_cord_micromechanics_spec("2gt", core="fiberglass")
    ratio = cspec.n_cords_for_width(9.0) / cspec.n_cords_for_width(6.0)
    eta_9_matched = belt_cord_tension_loss_factor(
        18.0 * ratio, eta_taut=0.065, eta_crimp=0.28, width_mm=9.0
    )
    assert eta_9_matched == pytest.approx(eta_6, rel=1e-12)

    # Softer matrix at elevated chamber temp lowers radial confinement -> higher crimp share
    eta_cold = belt_cord_tension_loss_factor(
        9.0, eta_taut=0.065, eta_crimp=0.28, matrix_modulus_retention=1.0
    )
    eta_hot = belt_cord_tension_loss_factor(
        9.0, eta_taut=0.065, eta_crimp=0.28, matrix_modulus_retention=0.6
    )
    assert eta_hot > eta_cold


# ---------------------------------------------------------------------------
# 2. Belt subsystem breakdown & full printer modal FEA tension sweep
# ---------------------------------------------------------------------------


def test_belt_damping_breakdown_tension_sweep_and_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    """belt_damping_breakdown narrows monotonically with pretension and respects the toggle."""
    import printsim.fea.modal_damping as md
    from printsim.fea.components import operating_belt
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml"))
    det = compute_drive_stiffness_details_n_per_m(asm, "Y")
    belt = operating_belt(asm.spec)

    tensions = (5.0, 9.0, 18.0, 36.0, 65.0, 120.0)
    zetas = [belt_damping_breakdown(belt, det, tension_n=t).damping_ratio for t in tensions]
    for a, b in zip(zetas, zetas[1:]):
        assert a > b, f"Expected monotonic damping drop with tension, got {zetas}"
    # 5 N vs 120 N belt damping ratio drops significantly (> 1.5x)
    assert zetas[0] / zetas[-1] > 1.5

    # Turning off TENSION_DEPENDENT_BELT_CORD_LOSS restores constant table fallback across tensions
    monkeypatch.setattr(md, "TENSION_DEPENDENT_BELT_CORD_LOSS", False)
    const_z = [belt_damping_breakdown(belt, det, tension_n=t).damping_ratio for t in (5.0, 9.0, 65.0)]
    assert const_z[0] == pytest.approx(const_z[1], rel=1e-12) == pytest.approx(const_z[2], rel=1e-12)


def test_full_modal_fea_drive_damping_decreases_monotonically_with_tension() -> None:
    """Full CoreXY modal solve: drive peak sharpens monotonically as belt tension increases."""
    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    damps_y: list[float] = []
    freqs_y: list[float] = []
    for t_n in (6.0, 9.0, 18.0, 36.0, 65.0):
        sp = spec.model_copy(deep=True)
        sp.gantry.belt.pretension_n = t_n
        mod = solve_modal_fea(build_assembly(sp))
        assert mod.shaper_y is not None
        damps_y.append(float(mod.shaper_y.damping_ratio))
        freqs_y.append(float(mod.shaper_y.effective_freq_hz))

    for a, b in zip(damps_y, damps_y[1:]):
        assert a > b, f"Expected Y drive damping to drop monotonically with tension, got {damps_y}"
    for a, b in zip(freqs_y, freqs_y[1:]):
        assert b > a, f"Expected Y drive frequency to rise monotonically with tension, got {freqs_y}"


# ---------------------------------------------------------------------------
# 3. Unresolved upper-mode quadrature floor (non-double-counting)
# ---------------------------------------------------------------------------


def test_effective_unresolved_upper_mode_height_quadrature_floor() -> None:
    """Resolved FE modes in [1.15, 1.85]x deduct in quadrature; bare peaks stay bit-identical."""
    f_p, zeta, h = 50.0, 0.06, UNRESOLVED_UPPER_MODE_HEIGHT

    # 1. Bare peak (no secondary modes): unchanged
    assert effective_unresolved_upper_mode_height(f_p, (), zeta, h) == pytest.approx(h, rel=1e-12)

    # 2. Out-of-band modes (0.85x and 2.3x): do not deduct from the upper-band stand-in
    out_of_band = [(0.85 * f_p, 0.8), (2.30 * f_p, 0.8)]
    assert effective_unresolved_upper_mode_height(f_p, out_of_band, zeta, h) == pytest.approx(h, rel=1e-12)

    # 3. Small in-band FE mode (w < h): exact quadrature deduction sqrt(h^2 - w^2)
    small_sec = [(1.36 * f_p, 0.30)]
    w_small = _secondary_mode_psd_weight(1.36 * f_p, 0.30, f_p, zeta)
    assert 0.0 < w_small < h
    expected_rem = math.sqrt(h * h - w_small * w_small)
    assert effective_unresolved_upper_mode_height(f_p, small_sec, zeta, h) == pytest.approx(
        expected_rem, rel=1e-12
    )

    # 4. Strong resolved FE upper mode (w >= h): drops stand-in to 0 (no double-counting)
    strong_sec = [(1.60 * f_p, 0.90)]
    w_strong = _secondary_mode_psd_weight(1.60 * f_p, 0.90, f_p, zeta)
    assert w_strong >= h
    assert effective_unresolved_upper_mode_height(f_p, strong_sec, zeta, h) == 0.0

    # Verify synthesize_axis_psd matches exact closed form with strong resolved FE mode (no phantom 1.4x)
    freqs = np.linspace(5.0, 220.0, 216)
    _, psd = synthesize_axis_psd(
        "X", f_p, secondary_modes=strong_sec, damping_primary=zeta, damping_secondary=zeta,
        freqs_hz=freqs, upper_mode_height=h,
    )
    expected = 0.008 + _mobility_psd(freqs, f_p, zeta) + w_strong * _mobility_psd(freqs, 1.60 * f_p, zeta)
    np.testing.assert_allclose(psd, expected * 100.0 / expected.max(), rtol=1e-12)

    # And zv_readiness does not mark a phantom stand-in when FE already resolved the upper band
    graph = calibrate_axis_shapers(
        "X", f_p, secondary_modes=strong_sec, psd_damping_ratio=zeta,
        shaper_firmware="klipper_legacy", include_step_response=False, upper_mode_height=h,
    )
    assert graph.zv_readiness is not None
    assert not any(p.get("stand_in") for p in graph.zv_readiness["peaks"])


def test_non_double_counting_tightens_shaketune_legend_rms() -> None:
    """Eliminating upper-mode double-counting cuts Shake&Tune legend RMS well below 1.5 pp."""
    from printsim.engine import evaluate_printer
    from printsim.kb.shaper_benchmarks import build_benchmark_spec, load_shaper_benchmarks

    rows = {e["id"]: e for e in load_shaper_benchmarks()["machines"]}
    names = ("ZV", "MZV", "EI", "2HUMP_EI", "3HUMP_EI")
    sq_err: list[float] = []
    for row_id, axes in (("voron_24_250_tap_richardjm", ("x", "y")), ("voron_24_300_tap_turtdev", ("x",))):
        entry = rows[row_id]
        spec = build_benchmark_spec(entry)
        spec.kinematics.shaper_firmware = "klipper_legacy"
        modal = evaluate_printer(spec, include_advanced_analysis=False).modal_fea
        for ax in axes:
            graph = modal.shaper_graph_x if ax == "x" else modal.shaper_graph_y
            fits = entry["measured"][f"{ax}_fits"]
            cands = {c.name: c.vibrations_pct for c in graph.candidates}
            sq_err += [(cands[n] - float(fits[n]["vibrations_pct"])) ** 2 for n in names]
    rms = math.sqrt(sum(sq_err) / len(sq_err))
    assert rms < 1.5, f"Expected Shake&Tune legend RMS < 1.5 pp after non-double-counting, got {rms:.3f}"


"""Passive force, work and telemetry checks for the optional nonlinear spans."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from printsim.sil.dq_feedback import DQCoreXYFeedback
from printsim.sil.firmware_mechanics import MechanicsConfig
from printsim.sil.firmware_supply import SupplyConfig
from printsim.sil.plant import PlantParams

CLOCK = 20_000_000
LINEAR = MechanicsConfig(
    span_gain=0.0, tension_exponent=0.0, end_imbalance=0.0, backlash_um=0.0, runout_um=0.0, creep_share=0.0
)
MODAL = PlantParams("modal", frame_mode_freq_hz=84.0, frame_mode_share_x=0.06, frame_mode_share_y=0.08)


def _step(p, h, drive=(0.0,) * 4):
    """Unpowered mechanics with externally specified forces in newtons."""
    speeds = p.mechanics.step(p, h, drive, (0.0,) * 4)
    for i, v in enumerate(speeds):
        p.pos[i] += h * v
        p.rotor_v[i] = 2.0 * v - p.rotor_v[i]
    p.substeps += 1


@pytest.mark.parametrize("frame", [False, True])
def test_zero_nonlinearity_recovers_linear_motion(frame):
    base = DQCoreXYFeedback(MODAL, CLOCK, frame=frame)
    other = DQCoreXYFeedback(MODAL, CLOCK, frame=frame, mechanics=LINEAR)
    assert base.mechanics is None and "mechanics" not in base.model_info()
    for p in (base, other):
        p.target[:] = [800, 780, 410, 390]
        p.advance(65000)
    for key in ("pos", "rotor_v", "xy", "xy_v", "frame_m", "current"):
        assert getattr(other, key) == pytest.approx(getattr(base, key), abs=2e-11, rel=0.0)
    assert other.mechanical_energy_j == pytest.approx(base.mechanical_energy_j, abs=1e-12)
    assert other.energy_residual_j == pytest.approx(0.0, abs=1e-12)


def test_span_length_and_unequal_ends_change_static_reaction():
    p = PlantParams("uniform", fixed_span_mm=0.0)

    # Only end 0 has a displacement. At x=0 the span length is halved.
    def stored(x, imbalance=0.0):
        cfg = replace(LINEAR, span_gain=0.5, origin_x_mm=x, end_imbalance=imbalance)
        m = DQCoreXYFeedback(p, CLOCK, mechanics=cfg)
        m.pos[:] = [2e-5, 0.0, 2e-5, 0.0]
        return m.mechanical_energy_j

    center = stored(150.0)
    assert stored(0.0) == pytest.approx(2.0 * center)
    assert stored(300.0) == pytest.approx(center / 1.5)
    assert stored(150.0, 0.10) == pytest.approx(1.1 * center)
    assert stored(150.0, -0.10) == pytest.approx(0.9 * center)


def test_pretension_scales_small_signal_stiffness_and_hardens_with_stretch():
    def secant(t, d):
        cfg = replace(LINEAR, tension_exponent=0.25, pretension_n=t)
        p = DQCoreXYFeedback(PlantParams("preload"), CLOCK, mechanics=cfg)
        p.pos[:] = [d] * 4
        return 2.0 * p.mechanical_energy_j / d**2

    assert secant(65.0, 1e-8) / secant(32.5, 1e-8) == pytest.approx(2.0**0.25)
    assert secant(65.0, 0.0006) > secant(65.0, 0.0001) > secant(65.0, 1e-8)


@pytest.mark.parametrize("direction", [-1, 1])
def test_unilateral_tension_and_slack_force(direction):
    cfg = replace(LINEAR, pretension_n=5.0)
    p = DQCoreXYFeedback(PlantParams("slack", rail_friction_n=0.0), CLOCK, mechanics=cfg)
    k = p.stiffness_n_m[0] / 2
    d = 4 * cfg.pretension_n / k
    p.pos[:] = [direction * d] * 4
    _step(p, 1e-10)
    fields = p.mechanics.sample_fields()
    assert fields["tension_n"] == [0.0, 0.0, 5.0, 5.0]
    assert fields["tight_tension_n"] == pytest.approx([15.0, 15.0, 5.0, 5.0])
    assert p.mechanics.metrics()["slack_ticks"] == 2
    # Beyond slack only one of the two tensile paths carries the force.
    assert p.xy_v[0] * p.axis_mass_kg[0] / 1e-10 == pytest.approx(direction * 30.0, rel=1e-6)


def test_backlash_has_zero_force_inside_gap_and_dissipates_on_engagement():
    cfg = replace(LINEAR, backlash_um=10.0)
    p = DQCoreXYFeedback(PlantParams("gap", rail_friction_n=0.0), CLOCK, mechanics=cfg)
    p.pos[:] = [4e-6] * 4
    assert p.mechanical_energy_j == 0.0
    _step(p, 40e-6)
    assert p.rotor_v == [0.0] * 4 and p.xy == [0.0, 0.0]
    p.rotor_v[:] = [0.2] * 4
    start = p.mechanical_energy_j
    _step(p, 40e-6)
    assert p.xy_v[0] > 0.0 and p.mechanics.viscous_j > 0.0
    assert p.mechanical_energy_j + p.dissipated_j == pytest.approx(start, abs=1e-12)


def test_once_per_turn_eccentricity_is_part_of_the_stored_energy():
    m = DQCoreXYFeedback(PlantParams("phase"), CLOCK, mechanics=replace(LINEAR, runout_um=8.0))
    for turns in (0.0, 1.0, 5.0):
        x = 0.04 * turns
        m.pos[:] = [x] * 4
        m.xy[0] = x
        assert m.mechanical_energy_j < 1e-28
        m.pos[:] = [x + 0.01] * 4
        m.xy[0] = x + 0.01
        # At +1/4 turn X0 and Y1 are stretched by +/-8 um.
        assert m.mechanical_energy_j == pytest.approx(0.25 * sum(m.stiffness_n_m) * (8e-6) ** 2)


def test_maxwell_relaxation_under_fixed_displacement():
    cfg = replace(LINEAR, creep_tau_s=0.001, creep_share=0.2)
    p = DQCoreXYFeedback(PlantParams("held"), CLOCK, mechanics=cfg)
    h, d = 40e-6, 1e-4
    p.pos[:] = [d, -d, d, -d]
    initial = p.mechanical_energy_j
    ratio = (cfg.creep_tau_s - h / 2) / (cfg.creep_tau_s + h / 2)
    k = 0.5 * p.stiffness_n_m[0]
    # Equal and opposite end forces balance the carriage. Supply exactly
    # the falling holding force of the two Maxwell branches at each midpoint.
    for i in range(100):
        hold = 0.5 * k * d * (1 - cfg.creep_share + cfg.creep_share * ratio**i * 0.5 * (1 + ratio))
        _step(p, h, (hold, -hold, hold, -hold))
    expected = d * (1 - ratio**100) * 1e6
    assert p.mechanics.sample_fields()["creep_um"] == pytest.approx([expected, -expected, 0.0, 0.0])
    assert p.pos == pytest.approx([d, -d, d, -d], abs=1e-13)
    assert p.mechanics.hysteresis_j == pytest.approx(k * cfg.creep_share * d * d * (1 - ratio**200))
    assert p.mechanical_energy_j + p.dissipated_j == pytest.approx(initial, abs=1e-13)


def test_elastic_forces_match_potential_gradient_at_noncentral_pose():
    # Independent virtual work check catches missing spatial stiffness
    # reaction forces and missing pulley Jacobians in the rotor equations.
    cfg = MechanicsConfig(runout_um=25.0, creep_share=0.0, damping_scale=0.0, pretension_n=10.0)
    p = DQCoreXYFeedback(PlantParams("gradient", rail_friction_n=0.0), CLOCK, mechanics=cfg)
    p.xy[:] = [0.072, 0.086]
    p.pos[:] = [0.15845, 0.15792, -0.0138, -0.01408]
    expected = []
    eps = 1e-9
    for coords in (p.pos, p.xy):
        for i, x in enumerate(coords):
            coords[i] = x + eps
            hi = p.mechanical_energy_j
            coords[i] = x - eps
            lo = p.mechanical_energy_j
            coords[i] = x
            expected.append((lo - hi) / (2 * eps))
    h = 1e-9
    _step(p, h)
    actual = [v * m / h for v, m in zip(p.rotor_v + p.xy_v, [p.rotor_mass_kg] * 4 + list(p.axis_mass_kg))]
    assert actual == pytest.approx(expected, abs=2e-6, rel=2e-7)


def test_unpowered_modal_assembly_is_passive_during_reversals():
    p = DQCoreXYFeedback(MODAL, CLOCK, mechanics=MechanicsConfig(pretension_n=12.0))
    p.rotor_v[:] = [0.4, 0.2, -0.3, 0.15]
    p.frame.frame_m[:] = [6e-6, -3e-6]
    initial = previous = p.mechanical_energy_j
    for _ in range(450):
        _step(p, 40e-6)
        energy = p.mechanical_energy_j
        assert energy <= previous + 1.0e-12
        previous = energy
    assert 0.0 < previous < initial
    assert p.mechanics.hysteresis_j > 0.0 and p.peak_frame_m > 0.0
    assert p.dissipated_j + previous == pytest.approx(initial, abs=1e-10)


def test_motion_converges_with_timestep_refinement():
    def endpoint(dt):
        p = DQCoreXYFeedback(replace(MODAL, dt_plant_s=dt), CLOCK, mechanics=MechanicsConfig())
        p.target[:] = [1900, 1800, 910, 970]
        p.advance(30000)
        return p.xy

    fine = endpoint(1e-6)
    errors = [math.dist(endpoint(dt), fine) for dt in (40e-6, 20e-6, 10e-6)]
    assert errors[2] < errors[1] < errors[0] < 3e-6


def test_dq_shared_bus_and_nonuniform_shaft_loads_close_all_work_balances():
    m = DQCoreXYFeedback(
        MODAL,
        CLOCK,
        mechanics=MechanicsConfig(),
        supply=SupplyConfig(),
        load_bias_a=(0.22, -0.08, 0.1, 0.0),
    )
    assert m.model_info()["mechanics"]["span_order"] == ["X0", "X1", "Y0", "Y1"]
    for i in range(200):
        m.target[:] = [12 * i, 12 * i, 7 * i, 7 * i]
        m.advance(m.clock + (1, 150, 800, 999)[i % 4])
    fields = m.mechanics.sample_fields()
    metrics = m.mechanics.metrics()
    json.dumps([m.model_info(), fields, metrics], allow_nan=False)
    assert all(len(row) == 4 for row in fields.values())
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["peak_runout_um"] > 0 and metrics["peak_creep_um"] > 0.0
    assert metrics["min_tension_n"] < 65.0 < metrics["peak_tension_n"]
    for residual in (
        metrics["mechanics_residual_j"],
        m.energy_residual_j,
        m.electrical_energy_residual_j,
        m.thermal_residual_j,
        m.supply.supply_residual_j,
    ):
        assert abs(residual) < 1e-10


@pytest.mark.parametrize(
    "bad",
    [
        dict(pretension_n=0.0),
        dict(span_gain=1.0),
        dict(creep_tau_s=0.0),
        dict(creep_share=1.0),
        dict(end_imbalance=-1.0),
        dict(damping_scale=-1.0),
        dict(runout_um=1.0e5),
        dict(backlash_um=-0.1),
        dict(origin_x_mm=math.inf),
        dict(tension_exponent=-0.01),
    ],
)
def test_invalid_geometry_and_loss_parameters_fail_early(bad):
    with pytest.raises(ValueError):
        DQCoreXYFeedback(MODAL, CLOCK, mechanics=MechanicsConfig(**bad))

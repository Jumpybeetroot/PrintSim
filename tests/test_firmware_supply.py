"""Checks for the DC link shared by all four drives in the firmware lab."""

from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError

import pytest

from printsim.sil.dq_feedback import DQCoreXYFeedback
from printsim.sil.firmware_supply import SharedSupply, SupplyCollapseError, SupplyConfig
from printsim.sil.plant import PlantParams
from printsim.sil.print_soak import PrintSoakConfig

CLOCK = 20_000_000
STEP = 800  # 40 microseconds
H = STEP / CLOCK


def test_ideal_supply_default_retains_the_existing_drive_model():
    p = PlantParams("ideal", v_bus_usable_v=24.0 * 0.92)
    default = DQCoreXYFeedback(p, CLOCK)
    explicit = DQCoreXYFeedback(p, CLOCK, supply=None)
    assert default.supply is explicit.supply is None
    assert "supply" not in default.model_info()
    for m in (default, explicit):
        m.flux_lsb[:] = [2500] * 4
        m.advance(3 * STEP)
        assert m.peak_applied_v == p.v_bus_usable_v
        assert m.vd_v == [p.v_bus_usable_v] * 4
    assert default.id_a == explicit.id_a
    assert default.electrical_work_j == explicit.electrical_work_j


def test_supply_metadata_and_idle_state():
    config = SupplyConfig(brake_resistance_ohm=12.0)
    assert config.capacitance_uf == PrintSoakConfig.nominal_bulk_capacitance_uf
    with pytest.raises(FrozenInstanceError):
        config.source_limit_a = 2.0
    m = DQCoreXYFeedback(PlantParams("idle", v_bus_usable_v=48.0 * 0.92), CLOCK, supply=config)
    info = json.loads(json.dumps(m.model_info(), allow_nan=False))["supply"]
    assert info["nominal_v"] == pytest.approx(48.0)
    assert info["brake_threshold_v"] == pytest.approx(52.5)
    m.advance(2 * STEP)
    dc = m.supply
    assert dc.power_w == dc.source_a == dc.brake_w == 0.0
    assert dc.min_bus_v == dc.voltage_v == dc.peak_bus_v == dc.nominal_v
    assert dc.supply_residual_j == 0.0
    assert json.loads(json.dumps(dc.metrics(), allow_nan=False)) == dc.metrics()


def test_regen_agrees_with_capacitor_work_and_scales_with_capacitance():
    previous = math.inf
    for cap in (2000.0, 4700.0, 10000.0):
        dc = SharedSupply(48.0, SupplyConfig(capacitance_uf=cap))
        dc.step(0.002, -350.0)
        # Closed-form capacitor voltage used by print_soak.
        expected = math.sqrt(48.0**2 + 2 * 0.7 / (cap * 1e-6))
        assert dc.voltage_v == pytest.approx(expected)
        assert 48.0 < dc.peak_bus_v < previous
        previous = dc.peak_bus_v
        assert dc.regen_j == pytest.approx(0.7)
        assert dc.power_w == -350.0 and dc.peak_regen_w == 350.0
        dc.step(0.001, 250.0)
        assert dc.voltage_v == pytest.approx(math.sqrt(48.0**2 + 2 * 0.45 / (cap * 1e-6)))
        assert dc.source_a == dc.source_j == dc.brake_j == 0.0
        assert dc.load_j == pytest.approx(0.25)
        assert abs(dc.supply_residual_j) < 1e-14


def test_source_impedance_equilibrium_and_current_limit():
    dc = SharedSupply(48.0, SupplyConfig(source_resistance_ohm=0.1, source_limit_a=4.0))
    load = 100.0
    for _ in range(500):
        dc.step(H, load)
    # High-voltage root of V*(Vn - V) = P*R.
    expected = 0.5 * (48.0 + math.sqrt(48.0**2 - 4 * load * 0.1))
    assert dc.voltage_v == pytest.approx(expected, abs=1e-11)
    assert dc.source_a == pytest.approx(load / expected, abs=1e-11)
    for _ in range(20):
        dc.step(H, 500.0)
    assert dc.source_a == dc.peak_source_a == 4.0
    assert dc.min_bus_v == dc.voltage_v < expected
    assert abs(dc.supply_residual_j) < 1e-12


def test_unloaded_source_recharge_converges_to_the_rc_solution():
    errors = []
    for n in (10, 20, 40):
        dc = SharedSupply(48.0, SupplyConfig(source_resistance_ohm=0.1, capacitance_uf=4700.0))
        dc.step(0.0001, 320.0)
        start = dc.voltage_v
        for _ in range(n):
            dc.step(0.0004 / n, 0.0)
        exact = 48.0 - (48.0 - start) * math.exp(-0.0004 / (0.1 * 0.0047))
        assert start < dc.voltage_v < 48.0
        errors.append(abs(dc.voltage_v - exact))
    assert errors[2] < errors[1] < errors[0] < 0.002


def test_brake_threshold_and_finite_resistor_power():
    kwargs = dict(capacitance_uf=1000.0, brake_threshold_v=50.0)
    strong = SharedSupply(48.0, SupplyConfig(**kwargs, brake_resistance_ohm=10.0))
    weak = SharedSupply(48.0, SupplyConfig(**kwargs, brake_resistance_ohm=100.0))
    bare = SharedSupply(48.0, SupplyConfig(capacitance_uf=1000.0))
    for dc in (strong, weak, bare):
        dc.step(0.001, -40.0)
        assert dc.brake_j == 0.0 and dc.voltage_v < 50.0
        dc.step(0.001, -200.0)
        assert dc.source_a == dc.source_j == 0.0
        assert abs(dc.supply_residual_j) < 1e-14
    assert strong.voltage_v == 50.0 < weak.voltage_v < bare.voltage_v
    assert strong.brake_j == pytest.approx(0.24 - 0.5 * 0.001 * (50.0**2 - 48.0**2))
    assert 0.0 < strong.brake_w < 50.0**2 / 10.0
    # The weak brake only conducts after the threshold crossing. Above
    # threshold, V^2 approaches the equilibrium 200 W * 100 ohm exponentially.
    active = (0.24 - 0.5 * 0.001 * (50.0**2 - 48.0**2)) / 200.0
    equilibrium = 200.0 * 100.0
    v2 = equilibrium + (50.0**2 - equilibrium) * math.exp(-2.0 * active / (0.001 * 100.0))
    assert weak.voltage_v**2 == pytest.approx(v2)
    assert strong.brake_j > weak.brake_j > bare.brake_j
    strong.step(H, 0.0)
    assert strong.brake_w == 0.0
    weak.step(H, 0.0)
    assert 50.0 < weak.voltage_v < weak.peak_bus_v
    assert weak.voltage_v == pytest.approx(weak.peak_bus_v * math.exp(-H / (0.001 * 100.0)))
    assert 0.0 < weak.brake_w <= weak.peak_brake_w


def test_shunt_switches_off_partway_through_discharge():
    dc = SharedSupply(
        48.0, SupplyConfig(capacitance_uf=1000.0, brake_threshold_v=50.0, brake_resistance_ohm=100.0)
    )
    dc.step(0.001, -600.0)
    start, previous_heat = dc.voltage_v, dc.brake_j
    assert start > 50.0
    # Above 50 V the 100 ohm shunt and constant 200 W load both discharge
    # the capacitor. After release only the load draws power.
    load = 200.0
    release = 0.5 * 0.001 * 100.0 * math.log((start**2 + 100.0 * load) / (50.0**2 + 100.0 * load))
    dc.step(release + 0.00015, load)
    assert dc.voltage_v**2 == pytest.approx(50.0**2 - 2.0 * 0.00015 * load / 0.001)
    assert dc.brake_j - previous_heat == pytest.approx(0.5 * 0.001 * (start**2 - 50.0**2) - release * load)
    assert dc.source_a == 0.0
    assert abs(dc.supply_residual_j) < 1e-14


def test_all_drives_share_sag_on_the_next_event():
    p = PlantParams("sag", v_bus_usable_v=24.0 * 0.92)
    cfg = SupplyConfig(capacitance_uf=250.0, source_limit_a=0.5)
    one = DQCoreXYFeedback(p, CLOCK, supply=cfg)
    all_four = DQCoreXYFeedback(p, CLOCK, supply=cfg)
    for m, n in ((one, 1), (all_four, 4)):
        m.flux_lsb[:n] = [2500] * n
        m.advance(STEP)
        dc = m.supply
        assert m.vd_v[:n] == pytest.approx([p.v_bus_usable_v] * n)
        assert dc.power_w == pytest.approx(n * m.vd_v[0] * m.id_a[0] / 2)
        assert dc.load_j == pytest.approx(m.electrical_work_j)
        sagged = dc.voltage_v
        m.advance(2 * STEP)
        assert m.vd_v[:n] == pytest.approx([sagged * 0.92] * n)
        assert abs(dc.supply_residual_j) < 1e-13
        assert m.electrical_work_j == pytest.approx(dc.load_j)
    assert one.supply.voltage_v > all_four.supply.voltage_v
    assert one.id_a[0] > all_four.id_a[0]
    assert all_four.supply.source_a == 0.5


def test_simultaneous_drives_exchange_regenerated_power_before_charging_the_bus():
    p = PlantParams("mixed", v_bus_usable_v=48.0 * 0.92)
    m = DQCoreXYFeedback(p, CLOCK, supply=SupplyConfig())
    m.rotor_v[:] = [1.4] * 4
    m.xy_v[0] = 1.4
    m.vel[:] = [2100] * 4
    m.torque[:] = [-1000, -1000, -1000, 1000]
    m.advance(STEP)
    # Initial currents are zero. Reconstruct each mean terminal power.
    powers = [(vd * d + vq * q) / 2 for vd, d, vq, q in zip(m.vd_v, m.id_a, m.vq_v, m.current)]
    assert min(powers) < 0.0 < max(powers)
    dc = m.supply
    assert dc.power_w == pytest.approx(sum(powers))
    assert dc.regen_j == pytest.approx(max(0.0, -sum(powers)) * H)
    assert dc.regen_j < -sum(min(0.0, power) for power in powers) * H
    assert dc.load_j - dc.regen_j == pytest.approx(m.electrical_work_j)
    assert abs(dc.supply_residual_j) < 1e-13


def test_coupled_energy_including_generation_and_braking():
    p = PlantParams("regen", v_bus_usable_v=48.0 * 0.92)
    cfg = SupplyConfig(capacitance_uf=500.0, brake_threshold_v=48.1, brake_resistance_ohm=10.0)
    m = DQCoreXYFeedback(p, CLOCK, supply=cfg)
    m.rotor_v[:] = [2.0] * 4
    m.xy_v[0] = 2.0
    m.vel[:] = [3000] * 4
    m.torque[:] = [-2000] * 4
    initial = m.mechanical_energy_j
    m.advance(6 * STEP)
    dc = m.supply
    assert dc.peak_bus_v >= 48.1 and dc.regen_j > dc.brake_j > 0.0
    m.vel[:] = [0] * 4
    m.torque[:] = [0] * 4
    m.advance(300 * STEP)
    assert dc.source_j > 0.0 and dc.load_j > 0.0
    delta_cap = 0.5 * dc.capacitance_f * (dc.voltage_v**2 - dc.nominal_v**2)
    losses = dc.brake_j + m.copper_loss_j + m.dissipated_j
    stored = delta_cap + m.mechanical_energy_j + m.magnetic_energy_j
    assert stored + losses == pytest.approx(initial + dc.source_j, rel=0.0, abs=1e-11)
    assert abs(dc.supply_residual_j) < 1e-12


@pytest.mark.parametrize("limit", [0.1, 1000.0])
def test_unattainable_demand_reports_collapse_instead_of_creating_energy(limit):
    dc = SharedSupply(24.0, SupplyConfig(capacitance_uf=10.0, source_limit_a=limit))
    with pytest.raises(SupplyCollapseError, match="DC bus collapse"):
        dc.step(H, 2000.0 if limit > 1.0 else 120.0)
    assert dc.voltage_v == 24.0 and dc.load_j == dc.source_j == 0.0


@pytest.mark.parametrize(
    "options",
    [
        dict(capacitance_uf=0.0),
        dict(capacitance_uf=math.nan),
        dict(source_limit_a=0.0),
        dict(source_resistance_ohm=math.inf),
        dict(brake_resistance_ohm=-1.0),
        dict(brake_threshold_v=50.0),
        dict(brake_resistance_ohm=10.0, brake_threshold_v=48.0),
    ],
)
def test_impossible_configuration_rejected(options):
    with pytest.raises(ValueError):
        SharedSupply(48.0, SupplyConfig(**options))

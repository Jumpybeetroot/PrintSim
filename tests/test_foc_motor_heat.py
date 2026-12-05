"""Drive-aware XY motor copper heat (``printsim.kinematics.motor_heat``).

Open- and closed-loop steppers hold ``run_current_a``, so their heat is ``2 I_run^2 R``. An FOC drive
draws the current its worst-direction peak torque needs (capped at ``run_current_a``), so its heat
follows the load. Checks: closed-form current/heat, open-loop values unchanged, monotonic load
response, spec-only path equal to the kinematics report, and the measured FOC wall power as an
upper bound on modelled copper heat.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from printsim.engine.invariants import example_spec_paths
from printsim.fea.components import compute_stepper_mount_temp_c
from printsim.geometry import build_assembly
from printsim.kinematics.motor_heat import xy_motor_heat_w, xy_motor_rms_current_a
from printsim.kinematics.solvers import DRIVE_UTILIZATION, analyze_kinematics
from printsim.schema import STEPPER_CATALOG, PrinterSpec, StepperSpec

EXAMPLES = example_spec_paths()
VORON = next(p for p in EXAMPLES if p.name == "corexy_voron_style.yaml")
HOT_CHAMBER = [
    p
    for p in EXAMPLES
    if PrinterSpec.from_yaml(p).frame.chamber_heater_id != "none"
    and PrinterSpec.from_yaml(p).kinematics.xy_stepper.motor_phases == 2
]


def _with(spec: PrinterSpec, **kin: object) -> PrinterSpec:
    data = spec.model_dump()
    data["kinematics"].update(kin)
    return PrinterSpec(**data)


def _ldo_2804ah(**over: object) -> StepperSpec:
    base = {k: v for k, v in STEPPER_CATALOG["ldo_2804ah"].items() if k in StepperSpec.model_fields}
    return StepperSpec(**{**base, **over})


@pytest.mark.parametrize("torque_nm", [0.0, 0.05, 0.21, 0.42, 0.50, 0.60])
def test_rms_current_for_torque_inverts_the_torque_curve(torque_nm: float) -> None:
    st = _ldo_2804ah()
    i = st.rms_current_for_torque_a(torque_nm)
    assert st.torque_at_rms_current_nm(i) == pytest.approx(torque_nm, rel=1e-9, abs=1e-12)


def test_rms_current_below_rated_is_linear_and_beyond_saturation_is_unreachable() -> None:
    st = _ldo_2804ah()  # 0.42 N*m at 2.8 A
    assert st.rms_current_for_torque_a(0.21) == pytest.approx(1.4, rel=1e-12)
    assert math.isinf(st.rms_current_for_torque_a(0.42 * (1.0 + 1.0 / 1.8)))


def test_copper_loss_is_two_phase_i2r_and_run_current_heat_is_unchanged() -> None:
    st = _ldo_2804ah(run_current_a=2.0)
    assert st.copper_loss_w(2.0) == pytest.approx(2.0 * 2.0**2 * 0.7, rel=1e-12)
    assert st.power_dissipation_w == st.copper_loss_w(st.run_current_a)
    assert st.estimated_winding_temp_c(80.0) == st.estimated_winding_temp_c(80.0, heat_w=st.power_dissipation_w)


def test_foc_current_is_torque_demand_over_utilization_capped_at_run_current() -> None:
    st = _ldo_2804ah(run_current_a=2.0)
    util = DRIVE_UTILIZATION["foc_servo"][0]
    t = 0.10
    assert xy_motor_rms_current_a(st, "foc_servo", t) == pytest.approx(2.8 * (t / util) / 0.42, rel=1e-12)
    assert xy_motor_rms_current_a(st, "foc_servo", 5.0) == 2.0  # unreachable torque -> driver limit
    for drive in ("open_loop_stepper", "closed_loop_stepper"):
        assert xy_motor_rms_current_a(st, drive, t) == 2.0


def test_open_loop_report_heat_is_still_run_current_heat() -> None:
    spec = PrinterSpec.from_yaml(VORON)
    rep = analyze_kinematics(build_assembly(spec))
    st = spec.kinematics.xy_stepper
    assert rep.motor_rms_current_a == st.run_current_a
    assert rep.motor_heat_w_each == st.power_dissipation_w
    assert rep.motor_est_temp_c == st.estimated_winding_temp_c(spec.frame.chamber_temp_c)


def test_foc_report_heat_matches_closed_form_from_peak_torque() -> None:
    spec = _with(PrinterSpec.from_yaml(VORON), drive_type="foc_servo")
    rep = analyze_kinematics(build_assembly(spec))
    st = spec.kinematics.xy_stepper
    util = DRIVE_UTILIZATION["foc_servo"][0]
    i_expected = min(st.rms_current_for_torque_a(rep.required_torque_peak_nm / util), st.run_current_a)
    assert rep.motor_rms_current_a == pytest.approx(i_expected, rel=1e-12)
    assert rep.motor_heat_w_each == pytest.approx(2.0 * i_expected**2 * st.phase_resistance_ohm, rel=1e-12)
    assert rep.required_torque_peak_nm >= max(rep.required_torque_x_nm, rep.required_torque_y_nm) - 1e-12


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_foc_heat_never_exceeds_open_loop_and_spec_path_matches_report(path: Path) -> None:
    base = PrinterSpec.from_yaml(path)
    open_loop = _with(base, drive_type="open_loop_stepper")
    foc = _with(base, drive_type="foc_servo")
    asm_ol, asm_foc = build_assembly(open_loop), build_assembly(foc)
    rep_ol, rep_foc = analyze_kinematics(asm_ol), analyze_kinematics(asm_foc)

    assert 0.0 < rep_foc.motor_heat_w_each <= rep_ol.motor_heat_w_each
    assert rep_foc.motor_est_temp_c <= rep_ol.motor_est_temp_c
    # A mount uses the highest copper loss among installed motors.
    assert xy_motor_heat_w(foc) == max(w.heat_w for w in rep_foc.rotary_windings)
    expected_open_heat = open_loop.kinematics.xy_stepper.power_dissipation_w
    if open_loop.architecture in ("box_cartesian", "cartesian_bedslinger"):
        expected_open_heat = max(
            motor.power_dissipation_w
            for kind, motor in ((open_loop.gantry.x_drive_kind, open_loop.kinematics.effective_x_stepper),
                                (open_loop.gantry.y_drive_kind, open_loop.kinematics.effective_y_stepper))
            if kind == "belt"
        )
    assert xy_motor_heat_w(open_loop) == expected_open_heat
    # Masses do not depend on motor heat, so the pre-pass and the real build agree.
    assert (asm_foc.x_moving_mass_kg, asm_foc.y_moving_mass_kg) == (
        asm_ol.x_moving_mass_kg,
        asm_ol.y_moving_mass_kg,
    )
    assert compute_stepper_mount_temp_c(foc)[1] <= compute_stepper_mount_temp_c(open_loop)[1]


def test_foc_heat_rises_with_acceleration_and_moving_mass() -> None:
    spec = _with(PrinterSpec.from_yaml(VORON), drive_type="foc_servo")
    heats = [
        analyze_kinematics(build_assembly(_with(spec, max_accel_mm_s2=a))).motor_heat_w_each
        for a in (4000.0, 8000.0, 16000.0)
    ]
    assert heats[0] < heats[1] < heats[2]

    heavy = spec.model_dump()
    heavy["toolhead"]["total_mass_g"] = float(heavy["toolhead"]["total_mass_g"]) + 400.0
    heavy_spec = PrinterSpec(**heavy)
    assert (
        analyze_kinematics(build_assembly(heavy_spec)).motor_heat_w_each
        > analyze_kinematics(build_assembly(spec)).motor_heat_w_each
    )


@pytest.mark.parametrize("path", HOT_CHAMBER, ids=lambda p: p.stem)
def test_foc_copper_heat_sits_below_measured_foc_wall_power(path: Path) -> None:
    """zruncho (Monolith Discord, 2026-11-24): TMC5160 at 2.5 A / 48 V ~25 W per motor at the wall,
    FOC (Ouroboros) 3-8 W per motor. Wall power also carries PSU, driver and iron losses, so the
    modelled FOC copper heat must sit below the 8 W upper end and well under open-loop heat.
    https://discord.com/channels/1227971059764953230/1571921827071270922/1574817819961462835
    """
    base = PrinterSpec.from_yaml(path)
    foc = _with(base, drive_type="foc_servo")
    p_foc = analyze_kinematics(build_assembly(foc)).motor_heat_w_each
    p_ol = analyze_kinematics(build_assembly(base)).motor_heat_w_each
    assert p_foc < 8.0
    assert p_foc / p_ol < 8.0 / 25.0

"""Drive-aware XY stepper copper heat.

An open-loop or closed-loop stepper driver holds its configured ``run_current_a`` whether or not
the move needs the torque, so its copper heat is ``P = 2 * I_run^2 * R``. An FOC drive commands the
quadrature current the load asks for, so its heat follows the torque demand instead.

FOC rule (conservative bound, no duty-cycle constant): the motor is taken to deliver its
worst-direction peak torque at ``max_accel`` all the time. That torque is the kinematics solver's
``t_req_max`` (moving mass incl. rotor inertia, plus friction). The RMS phase current is the
current that makes it at the FOC torque utilization, capped at ``run_current_a`` (the driver's
limit). Real prints spend part of the time cruising at friction torque, so actual heat is lower.

Sanity reference: zruncho (Monolith Discord, 2026-11-24) measured ~25 W per motor at the wall for
TMC5160 at 2.5 A / 48 V and 3-8 W per motor with FOC (Ouroboros + klipper-tmc4671), tuning-dependent:
https://discord.com/channels/1227971059764953230/1571921827071270922/1574817819961462835

Callers that hold only a ``PrinterSpec`` (stepper mount temperature, bracket E(T)) need the moving
masses, which come from the built assembly. For FOC specs ``xy_motor_heat_w`` runs one mass-only
pre-build plus kinematics pass, cached by spec content. Masses do not depend on motor heat, so
inside that pre-pass the run-current heat is used to break the recursion.
"""

from __future__ import annotations

import contextvars
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from printsim.schema import PrinterSpec, StepperSpec

_IN_PREPASS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "printsim_foc_heat_prepass", default=False
)
_HEAT_CACHE: OrderedDict[str, float] = OrderedDict()
_HEAT_CACHE_MAX = 128


def xy_motor_rms_current_a(stepper: StepperSpec, drive_type: str, peak_torque_nm: float) -> float:
    """Per-motor RMS phase current (A) that sets the copper heat for ``drive_type``.

    Open- and closed-loop steppers: ``run_current_a``. FOC: the current that makes
    ``peak_torque_nm`` at the FOC torque utilization, capped at ``run_current_a``.
    """
    if drive_type != "foc_servo":
        return float(stepper.run_current_a)
    from printsim.kinematics.solvers import DRIVE_UTILIZATION

    util = DRIVE_UTILIZATION["foc_servo"][0]
    i_req = stepper.rms_current_for_torque_a(max(float(peak_torque_nm), 0.0) / util)
    return float(min(i_req, stepper.run_current_a))


def installed_xy_steppers(spec: PrinterSpec) -> list[tuple[str, StepperSpec]]:
    """Group coupled rotary drives, or identify each installed independent-axis stepper."""
    if spec.architecture not in ("box_cartesian", "cartesian_bedslinger"):
        return [("XY", spec.kinematics.xy_stepper)]
    axes = (
        ("X", spec.gantry.x_drive_kind, spec.kinematics.effective_x_stepper),
        ("Y", spec.gantry.y_drive_kind, spec.kinematics.effective_y_stepper),
    )
    return [(axis, motor) for axis, kind, motor in axes if kind == "belt"]


@dataclass
class RotaryWinding:
    axis: str
    stepper: StepperSpec
    current_a: float
    heat_w: float
    temp_c: float
    voltage_efficiency_pct: float

    @property
    def overcurrent(self) -> bool:
        return self.current_a > 1.05 * self.stepper.rated_current_a

    @property
    def thermal_risk(self) -> bool:
        return self.temp_c > self.stepper.max_winding_temp_c - 10.0


def estimate_rotary_winding(
    spec: PrinterSpec, axis: str, motor: StepperSpec, torque_nm: float, max_rpm: float,
) -> RotaryWinding:
    current = xy_motor_rms_current_a(motor, spec.kinematics.drive_type, torque_nm)
    heat_w = motor.copper_loss_w(current)
    temp_c = motor.estimated_winding_temp_c(spec.frame.chamber_temp_c, heat_w=heat_w)
    return RotaryWinding(
        axis,
        motor,
        current,
        heat_w,
        temp_c,
        100.0 * motor.dynamic_voltage_efficiency(0.7 * max_rpm, winding_temp_c=temp_c),
    )


def xy_motor_heat_w(spec: PrinterSpec) -> float:
    """Largest installed XY rotary winding copper loss (W at 25°C) used for mount heating.

    Non-FOC drives return ``power_dissipation_w`` with no build. FOC specs run one cached mass-only
    pre-pass to find the load-dependent heat of each installed winding.
    """
    steppers = installed_xy_steppers(spec)
    if not steppers:
        return 0.0
    if spec.kinematics.drive_type != "foc_servo" or _IN_PREPASS.get():
        return max(motor.power_dissipation_w for _, motor in steppers)

    key = hashlib.sha1(spec.model_dump_json().encode("utf-8")).hexdigest()
    cached = _HEAT_CACHE.get(key)
    if cached is not None:
        _HEAT_CACHE.move_to_end(key)
        return cached

    from printsim.geometry.builder import build_assembly
    from printsim.kinematics.solvers import analyze_kinematics

    token = _IN_PREPASS.set(True)
    try:
        windings = analyze_kinematics(build_assembly(spec)).rotary_windings
        heat_w = max(winding.heat_w for winding in windings)
    finally:
        _IN_PREPASS.reset(token)

    _HEAT_CACHE[key] = heat_w
    while len(_HEAT_CACHE) > _HEAT_CACHE_MAX:
        _HEAT_CACHE.popitem(last=False)
    return heat_w

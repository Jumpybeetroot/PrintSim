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


def xy_motor_heat_w(spec: PrinterSpec) -> float:
    """Per-motor 25°C XY copper heat (W) from a spec alone, equal to the kinematics report's value.

    Non-FOC drives return ``power_dissipation_w`` with no build. FOC specs run one cached mass-only
    pre-pass (``build_assembly`` + ``analyze_kinematics``) and return its ``motor_heat_w_each``.
    """
    stepper = spec.kinematics.xy_stepper
    if spec.kinematics.drive_type != "foc_servo" or _IN_PREPASS.get():
        return float(stepper.power_dissipation_w)

    key = hashlib.sha1(spec.model_dump_json().encode("utf-8")).hexdigest()
    cached = _HEAT_CACHE.get(key)
    if cached is not None:
        _HEAT_CACHE.move_to_end(key)
        return cached

    from printsim.geometry.builder import build_assembly
    from printsim.kinematics.solvers import analyze_kinematics

    token = _IN_PREPASS.set(True)
    try:
        heat_w = float(analyze_kinematics(build_assembly(spec)).motor_heat_w_each)
    finally:
        _IN_PREPASS.reset(token)

    _HEAT_CACHE[key] = heat_w
    while len(_HEAT_CACHE) > _HEAT_CACHE_MAX:
        _HEAT_CACHE.popitem(last=False)
    return heat_w

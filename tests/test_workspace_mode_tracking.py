"""Workspace frequency map: the bed-centre X and Y modes are followed across the bed.

`compute_workspace_frf_map` used to re-pick, at every grid point independently, the mode with the
largest ringing weight per axis. On FOC AWD CoreXY drives the stiff, heavily damped servos let
motor-differential modes share the Y ringing weight off-centre, and the pick hopped between two
distinct, continuous eigenvalue branches from one grid point to the next (Y up to +/-22 %, maps
left/right asymmetric by up to 46 % on mirror-symmetric gantries). The map now follows the centre
mode by eigenpair continuation (`_continue_eigenpairs`).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import printsim.fea.mechatronics as mech
from printsim.fea import solve_modal_fea
from printsim.fea.mechatronics import DriveControlConfig, compute_workspace_frf_map
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

# Largest relative step between neighbouring points of a 13 x 13 map (grid spacing 0.075 of the
# bed) that a continuously followed mode may take. The followed modes of the FOC AWD examples take
# 6-10 %; the old per-point pick took 25-49 % where it hopped between branches.
MAX_NEIGHBOUR_STEP = 0.12
# Mirror symmetry (u -> 1 - u) of the map of a left/right-symmetric gantry (followed: <= 0.17 %).
MAX_MIRROR_ASYMMETRY = 0.005


def _foc(spec: PrinterSpec) -> PrinterSpec:
    data = spec.model_dump()
    data["kinematics"]["drive_type"] = "foc_servo"
    return PrinterSpec.model_validate(data)


def _map(spec: PrinterSpec, grid_n: int) -> mech.WorkspaceFRFMap:
    asm = build_assembly(spec)
    modal = solve_modal_fea(asm)
    k = spec.kinematics
    cfg = DriveControlConfig(
        drive_type=k.drive_type,
        servo_vel_bw_hz=k.servo_vel_bw_hz,
        servo_pos_bw_hz=k.servo_pos_bw_hz,
        awd_sync_mode=k.awd_sync_mode,
        awd_equalizer_bw_hz=k.awd_equalizer_bw_hz,
        pin_rotor_ff=k.pin_rotor_ff,
        toolhead_imu_active_damping=k.toolhead_imu_active_damping,
        mode_space_torque_ff=k.mode_space_torque_ff,
    )
    return compute_workspace_frf_map(asm, modal, grid_n=grid_n, drive_cfg=cfg)


def _per_point_pick(models, coords, model_at):  # same signature as `mech._track_workspace_modes`
    return (
        [[float(m.coupled_freq_x_hz) for m in row] for row in models],
        [[float(m.coupled_freq_y_hz) for m in row] for row in models],
    )


def _oscillator_pair_state_matrix(f1_hz: float, f2_hz: float, zeta1: float, zeta2: float) -> np.ndarray:
    """State matrix of two uncoupled unit-mass damped oscillators."""
    w1, w2 = 2.0 * math.pi * f1_hz, 2.0 * math.pi * f2_hz
    K = np.diag([w1**2, w2**2])
    C = np.diag([2.0 * zeta1 * w1, 2.0 * zeta2 * w2])
    A = np.zeros((4, 4))
    A[:2, 2:] = np.eye(2)
    A[2:, :2] = -K
    A[2:, 2:] = -C
    return A


def _exact_eigenvalue(f_hz: float, zeta: float) -> complex:
    wn = 2.0 * math.pi * f_hz
    return complex(-zeta * wn, wn * math.sqrt(1.0 - zeta**2))


def test_continuation_follows_each_oscillator_through_a_frequency_crossing() -> None:
    """Closed form: two uncoupled damped oscillators swap frequency order; each is followed by identity.

    Oscillator 1 (zeta 0.40) goes 100 -> 160 Hz while oscillator 2 (zeta 0.65) goes 150 -> 120 Hz,
    the situation of the FOC AWD Y modes (they pass in |lambda| at different damping). Following by
    shape must land on each oscillator's exact eigenvalue; picking by frequency order would not.
    """
    A0 = _oscillator_pair_state_matrix(100.0, 150.0, 0.40, 0.65)
    A1 = _oscillator_pair_state_matrix(160.0, 120.0, 0.40, 0.65)
    eigvals, eigvecs = np.linalg.eig(A0)
    starts = []
    for f_hz, zeta in ((100.0, 0.40), (150.0, 0.65)):
        idx = int(np.argmin(np.abs(eigvals - _exact_eigenvalue(f_hz, zeta))))
        starts.append((complex(eigvals[idx]), eigvecs[:2, idx]))
    (lam_1, _), (lam_2, _) = mech._continue_eigenpairs(A0, A1, starts)
    exact_1, exact_2 = _exact_eigenvalue(160.0, 0.40), _exact_eigenvalue(120.0, 0.65)
    assert abs(lam_1 - exact_1) < 1e-9 * abs(exact_1)
    assert abs(lam_2 - exact_2) < 1e-9 * abs(exact_2)


@pytest.mark.parametrize("example", ["corexy_awd_300.yaml", "cw_fixed_gantry_300.yaml"])
def test_foc_awd_map_is_smooth_and_mirror_symmetric(example: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A left/right-symmetric FOC AWD gantry gives a symmetric map with no jumps between neighbours."""
    spec = _foc(PrinterSpec.from_yaml(EXAMPLES_DIR / example))
    wmap = _map(spec, grid_n=13)
    for grid in (wmap.freq_x_grid_hz, wmap.freq_y_grid_hz):
        g = np.asarray(grid)
        assert mech._max_neighbour_step(grid) <= MAX_NEIGHBOUR_STEP
        assert float(np.max(np.abs(g - g[:, ::-1]) / g)) <= MAX_MIRROR_ASYMMETRY
    # The hop to a heavily damped motor-differential mode no longer reads as a > 12 % corner drop
    assert wmap.worst_corner_drop_pct < 12.0
    # At the bed centre the followed modes are the ones the single-point model reports there
    mid = 6
    assert wmap.u_coords[mid] == pytest.approx(0.5)
    monkeypatch.setattr(mech, "_track_workspace_modes", _per_point_pick)
    picked = _map(spec, grid_n=13)
    assert wmap.freq_x_grid_hz[mid][mid] == picked.freq_x_grid_hz[mid][mid]
    assert wmap.freq_y_grid_hz[mid][mid] == picked.freq_y_grid_hz[mid][mid]


def test_foc_awd_old_per_point_pick_was_discontinuous(monkeypatch: pytest.MonkeyPatch) -> None:
    """The per-point pick this replaces hops on an over-damped servo (the regression it fixes).

    The hopping came from the FOC servo model's 120 Hz velocity loop, which over-damped the belt mode
    (zeta 0.28-0.45) so a motor-differential mode shared Y off-centre. Before the servo loop was closed
    explicitly (audit B-29) this map was also left/right asymmetric by up to 46 %; with the current-loop
    lag in the loop the 120 Hz map still hops but stays mirror-symmetric. At the 450 Hz default the
    belt mode is damped as in Kalico's simulator (zeta 0.11) and the per-point pick no longer hops.
    """
    spec = _foc(PrinterSpec.from_yaml(EXAMPLES_DIR / "cw_fixed_gantry_300.yaml"))
    monkeypatch.setattr(mech, "_track_workspace_modes", _per_point_pick)
    spec_120 = spec.model_copy(deep=True)
    spec_120.kinematics.servo_vel_bw_hz = 120.0
    wmap_120 = _map(spec_120, grid_n=13)
    assert mech._max_neighbour_step(wmap_120.freq_y_grid_hz) > 2.0 * MAX_NEIGHBOUR_STEP
    wmap = _map(spec, grid_n=13)
    assert spec.kinematics.servo_vel_bw_hz == 450.0
    assert mech._max_neighbour_step(wmap.freq_y_grid_hz) < MAX_NEIGHBOUR_STEP


@pytest.mark.parametrize(
    ("example", "drive_type"),
    [
        ("corexy_awd_300.yaml", "open_loop_stepper"),
        ("corexy_voron_style.yaml", "foc_servo"),
        ("cartesian_bedslinger.yaml", "open_loop_stepper"),
        ("delta_racer.yaml", "open_loop_stepper"),
    ],
)
def test_map_unchanged_where_one_mode_owns_each_axis(
    example: str, drive_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Following the centre mode reproduces the per-point pick exactly where no two modes share an axis.

    The delta's centre X/Y pair is degenerate (3-fold symmetry: its shape is not unique), so the delta
    keeps the per-point pick by design.
    """
    data = PrinterSpec.from_yaml(EXAMPLES_DIR / example).model_dump()
    data["kinematics"]["drive_type"] = drive_type
    spec = PrinterSpec.model_validate(data)
    tracked = _map(spec, grid_n=5)
    monkeypatch.setattr(mech, "_track_workspace_modes", _per_point_pick)
    picked = _map(spec, grid_n=5)
    assert tracked.freq_x_grid_hz == picked.freq_x_grid_hz
    assert tracked.freq_y_grid_hz == picked.freq_y_grid_hz

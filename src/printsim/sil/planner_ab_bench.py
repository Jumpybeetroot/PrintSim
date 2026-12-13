"""End-to-end Kalico Motion-Planner A/B SIL Bench, Torture Corpus, Belt & Fleet Stress.

Closes the full verification loop for Kalico's curvature-aware junction planner,
CoreXY ``box`` acceleration envelope, adaptive ``arc_tolerance``, zero-stop
:math:`C^2` quintic input-smoother crossfading (``blend_time`` / ``shaper_blend_time``),
Arachne ``instantaneous_width_change_velocity``, ``max_extrude_flow``,
``ControlMPC`` ``filament_lookahead_time``, Workstream 4B blended firmware
retraction + sloped ``ramp`` / bed-bounds-safe ``spiral`` Z-hop
(``retract_blend_dist`` / ``unretract_blend_dist`` / ``z_hop_type``),
Workstream 4D asymmetric braking + piecewise velocity-tapered acceleration
(``decel_accel_ratio`` / ``max_decel`` / ``accel_taper_*``), Track 5A
post-shaper corner deviation planning (``shaped_corner_deviation`` /
``shaped_corner_min_accel_ratio``), and Track 5C post-shaper G2/G3 arc/circle
radial pre-expansion (``shaper_pre_expand`` / ``shaper_pre_expand_include_belt``) by:

1. Booting **real** ``klippy.py`` twice on identical multi-physics torture G-code
   jobs (**Baseline: stock Kalico** vs. **Tuned: opt-in planner/crossfade stack**),
   decoding the real binary ``msgproto`` MCU wire stream (``queue_step``,
   ``queue_step_hp``, ``queue_pwm_out``), and replaying both into PrintSim's
   25 kHz coupled FOC physical plant (:mod:`printsim.sil.wire_to_plant`).
2. Auditing exact ground-truth geometric contour error (``stray_um``, ``missed_um``,
   ``ringing_tail_um``), follower-axis extrusion/PA bead-width error & corner blob
   volume, volumetric flow cap compliance, and real step-timing monotonicity /
   CoreXY A-B sync across live :math:`C^2` shaper crossfades.
3. Stress-testing ``accel_envelope: box`` diagonal accelerations on PrintSim's
   nonlinear per-span belt + Galerkin flapping + gantry yaw-racking bridge
   (:mod:`printsim.sil.belt_sil_bridge`) at both bed center and off-center corner.
4. Stress-testing real decoded trajectories across PrintSim's 4-printer CoreXY
   regression fleet (both open-loop steppers with missed-step detection and
   closed-loop FOC drives) under ``df in [-5%, +5%]`` belt mistuning.
5. Running the lagged-hotend ``ControlMPC`` ``filament_lookahead_time`` A/B bench
   (:func:`printsim.sil.kalico_extruder_mpc.run_mpc_lookahead_ab_bench`).

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import dataclasses
import html
import math
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from .belt_sil_bridge import BeltSilConfig, SilTrajectory, run_belt_sil
from .kalico_extruder_mpc import MpcLookaheadABResult, run_mpc_lookahead_ab_bench
from printsim.resources import RESOURCE_ROOT

from .klippy_batch import batch_geometry_kwargs, generate_dual_ouroboros_batch_cfg, is_klippy_batch_available
from .plant import PlantParams
from .serval_bench import (
    SERVAL_FLEET_SPECS,
    CornerDeviationAudit,
    FollowerPAAudit,
    audit_corner_deviation,
    audit_follower_pa,
)
from .stepper_plant import StepperDriveParams, simulate_2d_trajectory_on_plant
from .trajectory_io import PlannerTrajectory
from .wire_to_plant import WirePlantConfig, WireToPlantResult, replay_klippy_batch_to_plant

FILAMENT_AREA_175_MM2 = math.pi * (1.75 * 0.5) ** 2


# ---------------------------------------------------------------------------
# Realistic Slicer G-Code Torture Corpus
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TortureJob:
    """Single canonical slicer-pattern G-code job with exact geometric reference."""

    job_id: str
    title: str
    focus_area: str
    start_xy_mm: tuple[float, float]
    gcode_text: str
    reference_xy_mm: np.ndarray
    max_expected_flow_mm3_s: float | None = None
    has_feature_shaper_switches: bool = False


def _sample_arc_points(
    cx: float,
    cy: float,
    radius: float,
    theta_start: float,
    theta_end: float,
    n_pts: int = 96,
) -> list[tuple[float, float]]:
    thetas = np.linspace(theta_start, theta_end, max(4, n_pts))
    return [(cx + radius * math.cos(th), cy + radius * math.sin(th)) for th in thetas]


def _build_mixed_geometry_shell_job() -> TortureJob:
    """Straight -> 90° corner -> R=10 mm G3 fillet -> R=2.5 mm G2 hole -> 45° diagonal."""
    x0, y0 = 120.0, 120.0
    e_per_mm = 0.033  # ~0.4 mm x 0.2 mm bead on 1.75 mm filament
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
        "SET_PRINT_FEATURE FEATURE=outer_wall",
        # 1. Straight X leg (30 mm) -> sharp 90° corner at (150, 120)
        f"G1 X150.000 Y120.000 E{30.0 * e_per_mm:.5f} F24000",
        # 2. Straight Y leg (20 mm) into R=10 mm CCW fillet (center 140, 140)
        f"G1 X150.000 Y140.000 E{20.0 * e_per_mm:.5f} F24000",
        # 3. R=10 mm CCW quarter-circle arc (150,140) -> (140,150), center (140,140) => I-10 J0
        f"G3 X140.000 Y150.000 I-10.000 J0.000 E{(0.5 * math.pi * 10.0) * e_per_mm:.5f} F24000",
        # 4. Short straight into R=2.5 mm CW hole (two 180° G2 arcs, center 135, 147.5)
        f"G1 X135.000 Y150.000 E{5.0 * e_per_mm:.5f} F24000",
        f"G2 X135.000 Y145.000 I0.000 J-2.500 E{(math.pi * 2.5) * e_per_mm:.5f} F24000",
        f"G2 X135.000 Y150.000 I0.000 J2.500 E{(math.pi * 2.5) * e_per_mm:.5f} F24000",
        # 5. Switch to sparse_infill for 45° diagonal stress leg (box vs diamond!)
        "SET_PRINT_FEATURE FEATURE=sparse_infill",
        f"G1 X120.000 Y135.000 E{(15.0 * math.sqrt(2.0)) * e_per_mm:.5f} F30000",
        f"G1 X135.000 Y120.000 E{(15.0 * math.sqrt(2.0)) * e_per_mm:.5f} F30000",
        f"G1 X{x0:.3f} Y{y0:.3f} E{15.0 * e_per_mm:.5f} F30000",
        "M400",
    ]
    ref_pts: list[tuple[float, float]] = [
        (120.0, 120.0),
        (150.0, 120.0),
        (150.0, 140.0),
    ]
    ref_pts.extend(_sample_arc_points(140.0, 140.0, 10.0, 0.0, 0.5 * math.pi, n_pts=48)[1:])
    ref_pts.append((135.0, 150.0))
    ref_pts.extend(
        _sample_arc_points(135.0, 147.5, 2.5, 0.5 * math.pi, -0.5 * math.pi, n_pts=48)[1:]
    )
    ref_pts.extend(
        _sample_arc_points(135.0, 147.5, 2.5, -0.5 * math.pi, -1.5 * math.pi, n_pts=48)[1:]
    )
    ref_pts.extend([(120.0, 135.0), (135.0, 120.0), (120.0, 120.0)])
    return TortureJob(
        job_id="mixed_geometry_shell",
        title="Mixed Shell (90° Corner + R10/R2.5 Arcs + 45° Diagonal)",
        focus_area="curve_jd + box_envelope + arc_tolerance",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


def _build_arachne_thin_wall_job() -> TortureJob:
    """Arachne variable-width thin wall (rapid E/mm jumps) + high-flow burst for max_extrude_flow."""
    x0, y0 = 100.0, 130.0
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
        "SET_PRINT_FEATURE FEATURE=inner_wall",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0)]
    # 24 consecutive 2.0 mm segments along +X with oscillating Arachne widths (0.24..0.84 mm)
    cur_x = x0
    widths_mm = [0.24, 0.78, 0.28, 0.84, 0.30, 0.72, 0.25, 0.80]
    layer_h = 0.20
    for i in range(24):
        seg_len = 2.0
        cur_x += seg_len
        w = widths_mm[i % len(widths_mm)]
        e_mm = (w * layer_h * seg_len) / FILAMENT_AREA_175_MM2
        lines.append(f"G1 X{cur_x:.3f} Y{y0:.3f} E{e_mm:.5f} F21000")
        ref_pts.append((cur_x, y0))

    # High-flow straight burst: 0.65 mm wide x 0.25 mm tall at 550 mm/s => ~89 mm^3/s uncapped!
    # Tuned config sets max_extrude_flow: 50.0 mm^3/s -> must cap cruise speed cleanly.
    lines.append("SET_PRINT_FEATURE FEATURE=sparse_infill")
    burst_len = 60.0
    cur_y = y0 + burst_len
    e_burst = (0.65 * 0.25 * burst_len) / FILAMENT_AREA_175_MM2
    lines.append(f"G1 X{cur_x:.3f} Y{cur_y:.3f} E{e_burst:.5f} F33000")
    ref_pts.append((cur_x, cur_y))
    lines.append("M400")

    return TortureJob(
        job_id="arachne_thin_wall",
        title="Arachne Variable-Width Wall + High-Flow Cap Burst",
        focus_area="instantaneous_width_change_velocity + max_extrude_flow",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
        max_expected_flow_mm3_s=50.0,
    )


def _build_bed_mesh_zhop_layer_job() -> TortureJob:
    """Sloped curves straddling |axes_r[2]| = 0.05 bed-mesh threshold + Z-hop retract cycle."""
    x0, y0 = 110.0, 110.0
    e_per_mm = 0.033
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
        "SET_PRINT_FEATURE FEATURE=outer_wall",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0)]

    # Segment 1: R=12 mm quarter-circle with gentle bed-mesh slope (|dZ/ds| = 0.015 < 0.05)
    cx, cy, r = x0, y0 + 12.0, 12.0
    n_arc = 18
    cur_z = 0.200
    prev_x, prev_y = x0, y0
    for k in range(1, n_arc + 1):
        th = -0.5 * math.pi + (0.5 * math.pi) * (k / n_arc)
        nx = cx + r * math.cos(th)
        ny = cy + r * math.sin(th)
        ds = math.hypot(nx - prev_x, ny - prev_y)
        cur_z += 0.015 * ds
        lines.append(f"G1 X{nx:.3f} Y{ny:.3f} Z{cur_z:.4f} E{ds * e_per_mm:.5f} F21000")
        ref_pts.append((nx, ny))
        prev_x, prev_y = nx, ny

    # Segment 2: R=12 mm quarter-circle straddling steep slope (|dZ/ds| = 0.080 > 0.05 -> must disable curve boost)
    cx2, cy2 = prev_x - 12.0, prev_y
    for k in range(1, n_arc + 1):
        th = 0.0 + (0.5 * math.pi) * (k / n_arc)
        nx = cx2 + r * math.cos(th)
        ny = cy2 + r * math.sin(th)
        ds = math.hypot(nx - prev_x, ny - prev_y)
        cur_z += 0.080 * ds
        lines.append(f"G1 X{nx:.3f} Y{ny:.3f} Z{cur_z:.4f} E{ds * e_per_mm:.5f} F18000")
        ref_pts.append((nx, ny))
        prev_x, prev_y = nx, ny

    # Segment 3: Retract + Z-hop + travel + Z-down + unretract + short perimeter
    lines.extend([
        "G1 E-0.800 F3600",
        f"G0 Z{cur_z + 0.600:.4f} F1800",
        f"G0 X{x0:.3f} Y{y0:.3f} F30000",
        f"G0 Z{cur_z:.4f} F1800",
        "G1 E0.800 F3600",
        f"G1 X{x0 + 25.0:.3f} Y{y0:.3f} E{25.0 * e_per_mm:.5f} F18000",
        "M400",
    ])
    ref_pts.extend([(x0, y0), (x0 + 25.0, y0)])

    return TortureJob(
        job_id="bed_mesh_zhop_layer",
        title="Bed-Mesh Z-Slope Threshold + Z-Hop Retract Layer",
        focus_area="z_slope_gating + z_safety",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


def _build_multi_feature_crossfade_layer_job() -> TortureJob:
    """20+ rapid SET_PRINT_FEATURE shaper transitions (sub-40 ms chatter + dwell + bridge)."""
    x0, y0 = 110.0, 110.0
    e_per_mm = 0.033
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0)]
    cur_x, cur_y = x0, y0

    def _move(nx: float, ny: float, feed: int, extrude: bool = True) -> None:
        nonlocal cur_x, cur_y
        ds = math.hypot(nx - cur_x, ny - cur_y)
        if extrude and ds > 1e-6:
            lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{ds * e_per_mm:.5f} F{feed}")
        else:
            lines.append(f"G0 X{nx:.3f} Y{ny:.3f} F{feed}")
        ref_pts.append((nx, ny))
        cur_x, cur_y = nx, ny

    # 3 rapid multi-feature cycles (~21 SET_PRINT_FEATURE transitions, including short <40 ms legs)
    for cyc in range(3):
        oy = y0 + cyc * 14.0
        lines.append("SET_PRINT_FEATURE FEATURE=outer_wall")
        _move(x0 + 24.0, oy, 18000, True)
        lines.append("SET_PRINT_FEATURE FEATURE=inner_wall")
        _move(x0 + 24.0, oy + 6.0, 24000, True)
        # Rapid sub-40 ms overhang/gap-fill chatter (6 mm legs @ 300 mm/s = ~20 ms each!)
        lines.append("SET_PRINT_FEATURE FEATURE=overhang")
        _move(x0 + 18.0, oy + 6.0, 18000, True)
        lines.append("SET_PRINT_FEATURE FEATURE=sparse_infill")
        _move(x0 + 12.0, oy + 12.0, 30000, True)
        lines.append("SET_PRINT_FEATURE FEATURE=outer_wall")
        _move(x0 + 6.0, oy + 12.0, 18000, True)
        lines.append("SET_PRINT_FEATURE FEATURE=bridge")
        lines.append("M106 S255")
        _move(x0, oy + 12.0, 21000, True)
        lines.append("M106 S0")
        if cyc == 1:
            # Explicit dwell mid-schedule to verify causal clamp & transition recovery
            lines.append("G4 P10")
        lines.append("SET_PRINT_FEATURE FEATURE=travel")
        _move(x0, oy + 14.0, 30000, False)

    lines.append("SET_PRINT_FEATURE FEATURE=outer_wall")
    _move(x0 + 20.0, cur_y, 18000, True)
    lines.append("M400")

    return TortureJob(
        job_id="multi_feature_crossfade_layer",
        title="Multi-Feature Layer (22 Rapid Shaper Switches + Sub-40ms Chatter)",
        focus_area="zero_stop_c2_crossfade + xy_e_sync + stepcompress",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
        has_feature_shaper_switches=True,
    )


def _build_blended_retract_ramp_seams_job() -> TortureJob:
    """8-island G10/G0/G11 retraction + Z-hop torture job (Workstream 4B).

    Includes an island at ``X=0.25 mm`` (< 0.4 mm spiral radius) so bed-bounds-safe
    ``spiral`` Z-hop clamping is exercised alongside ``ramp`` + ``retract_blend_dist``
    under a strict 0.4 mm nozzle cross-section cap and ``max_extrude_flow``.
    """
    e_per_mm = 0.033  # 0.4 mm x 0.2 mm bead on 1.75 mm filament (strictly < 0.64 mm^2)
    islands: list[tuple[float, float]] = [
        (60.0, 60.0),
        (80.0, 60.0),
        (100.0, 60.0),
        (120.0, 60.0),
        (120.0, 80.0),
        (100.0, 80.0),
        (80.0, 80.0),
        (0.25, 80.0),  # Near X=0 bed boundary to verify spiral Z-hop bounds clamping
    ]
    x0, y0 = islands[0]
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.400",
        "G90",
        "M83",
        "G4 P20",
        "SET_PRINT_FEATURE FEATURE=outer_wall",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0)]
    sz = 5.0
    for idx, (ix, iy) in enumerate(islands):
        if idx > 0:
            lines.append("G10")
            lines.append(f"G0 X{ix:.3f} Y{iy:.3f} F30000")
            lines.append("G11")
            ref_pts.append((ix, iy))
        px, py = ix, iy
        for nx, ny in (
            (ix + sz, iy),
            (ix + sz, iy + sz),
            (ix, iy + sz),
            (ix, iy),
        ):
            ds = math.hypot(nx - px, ny - py)
            lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{ds * e_per_mm:.5f} F18000")
            ref_pts.append((nx, ny))
            px, py = nx, ny
    # Final 8th G10/G0/G11 hop back to island 0
    lines.extend([
        "G10",
        f"G0 X{x0:.3f} Y{y0:.3f} F30000",
        "G11",
        "M400",
    ])
    ref_pts.append((x0, y0))

    return TortureJob(
        job_id="blended_retract_ramp_seams",
        title="Blended Retract + Ramp/Spiral Z-Hop (8 Islands, Strict 0.4mm)",
        focus_area="retract_blend_dist + ramp/spiral_zhop + strict_cross_section",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
        max_expected_flow_mm3_s=50.0,
    )


def _build_high_speed_taper_asymmetric_brake_job() -> TortureJob:
    """950 mm/s mixed X/Y/45° diagonal + extruding corners (Workstream 4D).

    Exercises high-speed back-EMF voltage headroom on 48 V FOC and open-loop stepper
    drives under velocity-tapered acceleration + asymmetric braking.
    """
    x0, y0 = 40.0, 40.0
    e_per_mm = 0.020
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0)]
    waypoints: list[tuple[float, float, bool, int]] = [
        (240.0, 40.0, True, 57000),   # 200 mm +X @ 950 mm/s
        (240.0, 220.0, True, 57000),  # 180 mm +Y @ 950 mm/s (90° corner)
        (60.0, 40.0, False, 57000),   # 45° diagonal travel @ 950 mm/s
        (240.0, 220.0, True, 57000),  # 45° diagonal extrude @ 950 mm/s
        (40.0, 220.0, True, 57000),   # 200 mm -X @ 950 mm/s
        (40.0, 40.0, True, 57000),    # 180 mm -Y @ 950 mm/s
        (220.0, 220.0, False, 57000), # 45° diagonal travel @ 950 mm/s
        (40.0, 40.0, False, 57000),   # 45° diagonal return @ 950 mm/s
    ]
    px, py = x0, y0
    for nx, ny, extrude, feed in waypoints:
        ds = math.hypot(nx - px, ny - py)
        if extrude:
            lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{ds * e_per_mm:.5f} F{feed}")
        else:
            lines.append(f"G0 X{nx:.3f} Y{ny:.3f} F{feed}")
        ref_pts.append((nx, ny))
        px, py = nx, ny
    lines.append("M400")

    return TortureJob(
        job_id="high_speed_taper_asymmetric_brake",
        title="High-Speed 950 mm/s Taper + Asymmetric Braking (X/Y/45°)",
        focus_area="accel_taper_* + decel_accel_ratio/max_decel + peak_Vq",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


_SHAPED_CORNER_CIRCLE_CENTER_XY: tuple[float, float] = (115.0, 136.0)
_SHAPED_CORNER_CIRCLE_RADIUS_MM: float = 1.5


def _build_shaped_corner_precision_pareto_job() -> TortureJob:
    """Mixed 90°/45° corners + 1 mm notch + R=1.5 mm small circle (Track 5A).

    Exercises Kalico's post-shaper corner deviation planning
    (``shaped_corner_deviation`` + ``shaped_corner_min_accel_ratio``) across
    sharp 90°/45° corners, a 1×1 mm square notch, and a 24-segment polygonal
    ``R = 1.5 mm`` hole where shaper-blind SCV suffers severe radial shrinkage.
    """
    x0, y0 = 100.0, 100.0
    e_per_mm = 0.033
    feed = 18000  # 300 mm/s
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0)]
    px, py = x0, y0

    def _emit_to(nx: float, ny: float) -> None:
        nonlocal px, py
        ds = math.hypot(nx - px, ny - py)
        if ds > 1e-6:
            lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{ds * e_per_mm:.5f} F{feed}")
            ref_pts.append((nx, ny))
            px, py = nx, ny

    # 1. Sharp 90° corner + 45° chevron corners
    for nx, ny in (
        (120.0, 100.0),  # 20 mm +X leg -> 90° corner at (120, 100)
        (120.0, 115.0),  # 15 mm +Y leg -> 45° corner at (120, 115)
        (110.0, 125.0),  # 45° diagonal -> 45° corner at (110, 125)
        (100.0, 125.0),  # straight -X -> 90° corner at (100, 125)
    ):
        _emit_to(nx, ny)

    # 2. 1 mm × 1 mm square notch along X=100 (four consecutive 90° corners)
    for nx, ny in (
        (100.0, 130.0),
        (101.0, 130.0),
        (101.0, 131.0),
        (100.0, 131.0),
        (100.0, 136.0),
    ):
        _emit_to(nx, ny)

    # 3. Lead-in to isolated R = 1.5 mm polygonal circle (24 segments)
    cx, cy = _SHAPED_CORNER_CIRCLE_CENTER_XY
    rad = _SHAPED_CORNER_CIRCLE_RADIUS_MM
    _emit_to(cx - rad, cy)
    n_seg = 24
    for k in range(1, n_seg + 1):
        th = math.pi + (2.0 * math.pi * k) / float(n_seg)
        _emit_to(cx + rad * math.cos(th), cy + rad * math.sin(th))

    # 4. Exit leg to settle cleanly
    _emit_to(cx - rad, cy - 8.0)
    lines.append("M400")

    return TortureJob(
        job_id="shaped_corner_precision_pareto",
        title="Shaped Corner Precision Pareto (90°/45° + R1.5 Circle + 1mm Notch)",
        focus_area="shaped_corner_deviation + shaped_corner_min_accel_ratio + 2WD circle shrinkage",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


_TRACK5C_HOLE_R15_CENTER_XY: tuple[float, float] = (140.0, 150.0)
_TRACK5C_HOLE_R15_RADIUS_MM: float = 1.5
_TRACK5C_HOLE_R25_CENTER_XY: tuple[float, float] = (155.0, 150.0)
_TRACK5C_HOLE_R25_RADIUS_MM: float = 2.5


def _build_track5c_arc_pre_expand_holes_job() -> TortureJob:
    """Small G2 holes (R=1.5 mm, R=2.5 mm) + R=6 mm G3 fillet (Track 5C).

    Exercises Kalico's opt-in post-shaper G2/G3 arc radial pre-expansion
    (``[gcode_arcs] shaper_pre_expand: True`` with net physical toolhead
    coefficient ``include_belt: True``) against baseline, Track 5A slowdown,
    and naive motor-only pre-expansion (``include_belt: False``).
    """
    cx1, cy1 = _TRACK5C_HOLE_R15_CENTER_XY
    r1 = _TRACK5C_HOLE_R15_RADIUS_MM
    cx2, cy2 = _TRACK5C_HOLE_R25_CENTER_XY
    r2 = _TRACK5C_HOLE_R25_RADIUS_MM
    x0, y0 = cx1 - 12.0, cy1 + r1
    e_per_mm = 0.033
    feed = 14400  # 240 mm/s (fast enough to create clear shaper shrinkage on AWD & 2WD)
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
        # Tangent straight lead-in into R=1.5 mm full 360° G2 hole (two 180° arcs)
        f"G1 X{cx1:.3f} Y{cy1 + r1:.3f} E{12.0 * e_per_mm:.5f} F{feed}",
        f"G2 X{cx1:.3f} Y{cy1 - r1:.3f} I0.000 J{-r1:.3f} E{(math.pi * r1) * e_per_mm:.5f} F{feed}",
        f"G2 X{cx1:.3f} Y{cy1 + r1:.3f} I0.000 J{r1:.3f} E{(math.pi * r1) * e_per_mm:.5f} F{feed}",
        # Connector into R=2.5 mm full 360° G2 hole
        f"G1 X{cx2:.3f} Y{cy2 + r2:.3f} E{math.hypot(cx2 - cx1, (cy2 + r2) - (cy1 + r1)) * e_per_mm:.5f} F{feed}",
        f"G2 X{cx2:.3f} Y{cy2 - r2:.3f} I0.000 J{-r2:.3f} E{(math.pi * r2) * e_per_mm:.5f} F{feed}",
        f"G2 X{cx2:.3f} Y{cy2 + r2:.3f} I0.000 J{r2:.3f} E{(math.pi * r2) * e_per_mm:.5f} F{feed}",
        # Straight leg into 90° R=6.0 mm CCW G3 fillet (verifies C1 cosine endpoint ramp)
        f"G1 X{cx2 + 12.0:.3f} Y{cy2 + r2:.3f} E{12.0 * e_per_mm:.5f} F{feed}",
        f"G3 X{cx2 + 18.0:.3f} Y{cy2 + r2 + 6.0:.3f} I0.000 J6.000 E{(0.5 * math.pi * 6.0) * e_per_mm:.5f} F{feed}",
        f"G1 X{cx2 + 18.0:.3f} Y{cy2 + r2 + 14.0:.3f} E{8.0 * e_per_mm:.5f} F{feed}",
        "M400",
    ]
    ref_pts: list[tuple[float, float]] = [(x0, y0), (cx1, cy1 + r1)]
    ref_pts.extend(_sample_arc_points(cx1, cy1, r1, 0.5 * math.pi, -0.5 * math.pi, n_pts=64)[1:])
    ref_pts.extend(_sample_arc_points(cx1, cy1, r1, -0.5 * math.pi, -1.5 * math.pi, n_pts=64)[1:])
    ref_pts.append((cx2, cy2 + r2))
    ref_pts.extend(_sample_arc_points(cx2, cy2, r2, 0.5 * math.pi, -0.5 * math.pi, n_pts=64)[1:])
    ref_pts.extend(_sample_arc_points(cx2, cy2, r2, -0.5 * math.pi, -1.5 * math.pi, n_pts=64)[1:])
    ref_pts.append((cx2 + 12.0, cy2 + r2))
    ref_pts.extend(
        _sample_arc_points(cx2 + 12.0, cy2 + r2 + 6.0, 6.0, -0.5 * math.pi, 0.0, n_pts=32)[1:]
    )
    ref_pts.append((cx2 + 18.0, cy2 + r2 + 14.0))
    return TortureJob(
        job_id="track5c_arc_pre_expand_holes",
        title="Track 5C Arc Pre-Expansion (R1.5/R2.5 G2 Holes + R6 G3 Fillet)",
        focus_area="shaper_pre_expand + include_belt net toolhead shrinkage vs naive motor-only",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


def _build_scurve_c2_corner_spline_pareto_job() -> TortureJob:
    """90 deg corner + 45 deg diamond + 150 deg Benchy bow + Arachne width jump + M3 G1 hole."""
    x0, y0 = 110.0, 110.0
    e_per_mm = 0.033
    feed = 24000  # 400 mm/s
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
        # 1. Crisp 90 deg corner (28 mm +X -> 28 mm +Y)
        f"G1 X{x0 + 28.0:.3f} Y{y0:.3f} E{28.0 * e_per_mm:.5f} F{feed}",
        f"G1 X{x0 + 28.0:.3f} Y{y0 + 28.0:.3f} E{28.0 * e_per_mm:.5f} F{feed}",
        # 2. 45 deg diagonal leg (constant nominal bead width for clean viscoelastic PA audit)
        f"G1 X{x0 + 14.0:.3f} Y{y0 + 42.0:.3f} E{(14.0 * math.sqrt(2.0)) * e_per_mm:.5f} F{feed}",
        # 3. 150 deg acute Benchy bow apex (20 mm leg in, 150 deg turn, 20 mm leg out)
        f"G1 X{x0 + 34.0:.3f} Y{y0 + 42.0:.3f} E{20.0 * e_per_mm:.5f} F{feed}",
        f"G1 X{x0 + 16.679:.3f} Y{y0 + 32.000:.3f} E{20.0 * e_per_mm:.5f} F{feed}",
        # 4. Return straight leg into M3 (R=1.5 mm) 24-chord G1 hole
        f"G1 X{x0 + 16.679:.3f} Y{y0 + 14.000:.3f} E{18.0 * e_per_mm:.5f} F{feed}",
    ]
    ref_pts: list[tuple[float, float]] = [
        (x0, y0),
        (x0 + 28.0, y0),
        (x0 + 28.0, y0 + 28.0),
        (x0 + 14.0, y0 + 42.0),
        (x0 + 34.0, y0 + 42.0),
        (x0 + 16.679, y0 + 32.000),
        (x0 + 16.679, y0 + 14.000),
    ]
    cx, cy, r_hole = x0 + 16.679, y0 + 12.500, 1.5
    n_seg = 24
    px, py = x0 + 16.679, y0 + 14.000
    for k in range(1, n_seg + 1):
        th = 0.5 * math.pi - (2.0 * math.pi) * (k / n_seg)
        nx = cx + r_hole * math.cos(th)
        ny = cy + r_hole * math.sin(th)
        ds = math.hypot(nx - px, ny - py)
        lines.append(f"G1 X{nx:.4f} Y{ny:.4f} E{ds * e_per_mm:.5f} F14400")
        ref_pts.append((nx, ny))
        px, py = nx, ny
    lines.append("M400")
    return TortureJob(
        job_id="scurve_c2_corner_spline_pareto",
        title="C² Corner-Spline & Global C² S-Curve Pareto (Corners + Bow + Arachne + M3)",
        focus_area="corner_spline_tolerance + max_jerk S-curve + frame-rocking + viscoelastic PA",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


def _build_state_shape_full_stack_pareto_job() -> TortureJob:
    """Off-center corner + M3 G1 bolt hole + 2.5D scarf Z-ramp + 150 deg bow on 3D FEA map."""
    x0, y0 = 35.0, 35.0
    e_per_mm = 0.033
    feed = 18000  # 300 mm/s
    lines = [
        f"SET_KINEMATIC_POSITION X={x0:.3f} Y={y0:.3f} Z=0.200",
        "G90",
        "M83",
        "G4 P20",
        # 1. Off-center 90 deg corner (exercises spatial time_scale_shapers + cross-coupling + corner flare)
        f"G1 X{x0 + 25.0:.3f} Y{y0:.3f} E{25.0 * e_per_mm:.5f} F{feed}",
        f"G1 X{x0 + 25.0:.3f} Y{y0 + 25.0:.3f} E{25.0 * e_per_mm:.5f} F{feed}",
        # 2. Shallow 2.5D scarf Z-ramp corner (|dZ/ds| = 0.06 <= 0.15)
        f"G1 X{x0 + 45.0:.3f} Y{y0 + 25.0:.3f} Z1.400 E{20.0 * e_per_mm:.5f} F{feed}",
        f"G1 X{x0 + 45.0:.3f} Y{y0 + 45.0:.3f} Z2.600 E{20.0 * e_per_mm:.5f} F{feed}",
        # 3. 150 deg acute Benchy bow
        f"G1 X{x0 + 27.679:.3f} Y{y0 + 35.000:.3f} E{20.0 * e_per_mm:.5f} F{feed}",
    ]
    ref_pts: list[tuple[float, float]] = [
        (x0, y0),
        (x0 + 25.0, y0),
        (x0 + 25.0, y0 + 25.0),
        (x0 + 45.0, y0 + 25.0),
        (x0 + 45.0, y0 + 45.0),
        (x0 + 27.679, y0 + 35.000),
    ]
    # 4. Off-center M3 (R=1.5 mm) 24-chord G1 hole (exercises anisotropic G1 curve pre-expansion)
    cx, cy, r_hole = x0 + 27.679, y0 + 33.500, 1.5
    n_seg = 24
    px, py = x0 + 27.679, y0 + 35.000
    for k in range(1, n_seg + 1):
        th = 0.5 * math.pi - (2.0 * math.pi) * (k / n_seg)
        nx = cx + r_hole * math.cos(th)
        ny = cy + r_hole * math.sin(th)
        ds = math.hypot(nx - px, ny - py)
        lines.append(f"G1 X{nx:.4f} Y{ny:.4f} E{ds * e_per_mm:.5f} F14400")
        ref_pts.append((nx, ny))
        px, py = nx, ny
    lines.append("M400")
    return TortureJob(
        job_id="state_shape_full_stack_pareto",
        title="State+Shape Full Stack (3D FEA Time-Scaled Map + Cross-Coupling + Shape-Aware)",
        focus_area="time_scale_shapers + corexy_cross_coupling + shape_aware_shaping on 3D FEA plant",
        start_xy_mm=(x0, y0),
        gcode_text="\n".join(lines) + "\n",
        reference_xy_mm=np.asarray(ref_pts, dtype=float),
    )


def build_planner_torture_corpus() -> list[TortureJob]:
    """Return the 10 canonical real-slicer G-code torture jobs (Workstreams 1-4D, Track 5A/5C, C² S-Curve/Spline, State+Shape)."""
    return [
        _build_mixed_geometry_shell_job(),
        _build_arachne_thin_wall_job(),
        _build_bed_mesh_zhop_layer_job(),
        _build_multi_feature_crossfade_layer_job(),
        _build_blended_retract_ramp_seams_job(),
        _build_high_speed_taper_asymmetric_brake_job(),
        _build_shaped_corner_precision_pareto_job(),
        _build_track5c_arc_pre_expand_holes_job(),
        _build_scurve_c2_corner_spline_pareto_job(),
        _build_state_shape_full_stack_pareto_job(),
    ]


# ---------------------------------------------------------------------------
# Result Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SingleRunMetrics:
    """Audited wire-to-plant metrics for one Kalico configuration on one job."""

    passed: bool
    job_duration_s: float
    total_steps: int
    step_timing_ok: bool
    corexy_sync_ok: bool
    ab_max_skew_ms: float
    min_step_interval_us: float
    stray_um: float
    missed_um: float
    worst_geom_err_um: float
    ringing_tail_um: float
    peak_iq_a: float
    peak_vq_v: float
    missed_steps: int
    peak_flow_mm3_s: float
    steady_flow_mm3_s: float
    follower_pa: FollowerPAAudit
    xy_e_phase_lag_ms: float
    t_s: np.ndarray = dataclasses.field(repr=False)
    x_cmd_mm: np.ndarray = dataclasses.field(repr=False)
    y_cmd_mm: np.ndarray = dataclasses.field(repr=False)
    x_act_mm: np.ndarray = dataclasses.field(repr=False)
    y_act_mm: np.ndarray = dataclasses.field(repr=False)
    v_xy_mm_s: np.ndarray = dataclasses.field(repr=False)
    peak_frame_mode_um: float = 0.0
    viscoelastic_bead_rms_pct: float = 0.0
    e_final_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "job_duration_s": round(self.job_duration_s, 5),
            "total_steps": int(self.total_steps),
            "step_timing_ok": bool(self.step_timing_ok),
            "corexy_sync_ok": bool(self.corexy_sync_ok),
            "ab_max_skew_ms": round(self.ab_max_skew_ms, 4),
            "min_step_interval_us": round(self.min_step_interval_us, 3),
            "stray_um": round(self.stray_um, 3),
            "missed_um": round(self.missed_um, 3),
            "worst_geom_err_um": round(self.worst_geom_err_um, 3),
            "ringing_tail_um": round(self.ringing_tail_um, 3),
            "peak_iq_a": round(self.peak_iq_a, 3),
            "peak_vq_v": round(self.peak_vq_v, 2),
            "missed_steps": int(self.missed_steps),
            "peak_flow_mm3_s": round(self.peak_flow_mm3_s, 2),
            "steady_flow_mm3_s": round(self.steady_flow_mm3_s, 2),
            "follower_pa": self.follower_pa.to_dict(),
            "xy_e_phase_lag_ms": round(self.xy_e_phase_lag_ms, 3),
            "peak_frame_mode_um": round(self.peak_frame_mode_um, 3),
            "viscoelastic_bead_rms_pct": round(self.viscoelastic_bead_rms_pct, 3),
            "e_final_mm": round(self.e_final_mm, 5),
        }


@dataclasses.dataclass
class JobABComparison:
    """Side-by-side Baseline vs Tuned comparison for one torture job."""

    job_id: str
    title: str
    focus_area: str
    passed: bool
    time_saved_pct: float
    speedup_x: float
    geom_err_delta_um: float
    ringing_delta_um: float
    flow_cap_respected: bool
    baseline: SingleRunMetrics
    tuned: SingleRunMetrics
    notes: list[str] = dataclasses.field(default_factory=list)
    extra_checks: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "title": self.title,
            "focus_area": self.focus_area,
            "passed": bool(self.passed),
            "time_saved_pct": round(self.time_saved_pct, 2),
            "speedup_x": round(self.speedup_x, 3),
            "geom_err_delta_um": round(self.geom_err_delta_um, 3),
            "ringing_delta_um": round(self.ringing_delta_um, 3),
            "flow_cap_respected": bool(self.flow_cap_respected),
            "notes": list(self.notes),
            "baseline": self.baseline.to_dict(),
            "tuned": self.tuned.to_dict(),
        }
        if self.extra_checks:
            payload["extra_checks"] = dict(self.extra_checks)
        return payload


@dataclasses.dataclass
class BeltDiagonalStressCase:
    """Nonlinear per-span belt + yaw-racking stress result for one envelope/position."""

    label: str
    envelope: str
    bed_region: str
    min_span_tension_n: float
    max_span_tension_n: float
    any_slack: bool
    any_tooth_jump: bool
    peak_flap_um: float
    peak_yaw_error_um: float
    peak_nozzle_error_with_yaw_um: float
    peak_iq_a: float
    peak_vq_v: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class FleetPrinterStressResult:
    """Baseline vs Tuned stress verdict on one printer in the 4-printer regression fleet."""

    printer_name: str
    spec_path: str
    drive_type: str
    passed: bool
    baseline_duration_s: float
    tuned_duration_s: float
    time_saved_pct: float
    baseline_worst_err_um: float
    tuned_worst_err_um: float
    tuned_mistuned_worst_err_um: float
    tuned_peak_torque_util_pct: float
    missed_steps_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "spec_path": self.spec_path,
            "drive_type": self.drive_type,
            "passed": bool(self.passed),
            "baseline_duration_s": round(self.baseline_duration_s, 5),
            "tuned_duration_s": round(self.tuned_duration_s, 5),
            "time_saved_pct": round(self.time_saved_pct, 2),
            "baseline_worst_err_um": round(self.baseline_worst_err_um, 3),
            "tuned_worst_err_um": round(self.tuned_worst_err_um, 3),
            "tuned_mistuned_worst_err_um": round(self.tuned_mistuned_worst_err_um, 3),
            "tuned_peak_torque_util_pct": round(self.tuned_peak_torque_util_pct, 2),
            "missed_steps_detected": bool(self.missed_steps_detected),
        }


@dataclasses.dataclass
class PlannerABBenchReport:
    """Complete end-to-end A/B Motion-Planner, Belt, Fleet & Lagged-MPC SIL Report."""

    printer_name: str
    kalico_repo: str
    passed: bool
    jobs: list[JobABComparison]
    belt_stress: list[BeltDiagonalStressCase]
    fleet_stress: list[FleetPrinterStressResult]
    mpc_lookahead: MpcLookaheadABResult | None
    total_baseline_s: float
    total_tuned_s: float
    aggregate_time_saved_pct: float
    aggregate_speedup_x: float
    corpus_dt_s: float = 1.0 / 25_000.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "kalico_repo": self.kalico_repo,
            "passed": bool(self.passed),
            "total_baseline_s": round(self.total_baseline_s, 5),
            "total_tuned_s": round(self.total_tuned_s, 5),
            "corpus_dt_s": self.corpus_dt_s,
            "aggregate_time_saved_pct": round(self.aggregate_time_saved_pct, 2),
            "aggregate_speedup_x": round(self.aggregate_speedup_x, 3),
            "jobs": [j.to_dict() for j in self.jobs],
            "belt_stress": [b.to_dict() for b in self.belt_stress],
            "fleet_stress": [f.to_dict() for f in self.fleet_stress],
            "mpc_lookahead": (
                self.mpc_lookahead.to_dict() if self.mpc_lookahead is not None else None
            ),
        }


# ---------------------------------------------------------------------------
# Internal Signal Extraction & Auditing Helpers
# ---------------------------------------------------------------------------


def _slice_active_job_window(
    wp: WireToPlantResult,
    start_xy_mm: tuple[float, float],
) -> tuple[slice, float, float]:
    """Locate active job indices and return ``(slice, x_offset_mm, y_offset_mm)``."""
    t = np.asarray(wp.t_s, dtype=float)
    x = np.asarray(wp.x_cmd_mm, dtype=float)
    y = np.asarray(wp.y_cmd_mm, dtype=float)
    n = len(t)
    if n < 10:
        return slice(0, n), float(start_xy_mm[0]), float(start_xy_mm[1])

    vx = np.asarray(wp.vx_cmd_mm_s, dtype=float) if wp.vx_cmd_mm_s is not None else np.gradient(x, t)
    vy = np.asarray(wp.vy_cmd_mm_s, dtype=float) if wp.vy_cmd_mm_s is not None else np.gradient(y, t)
    v_xy = np.hypot(vx, vy)

    dist_start = np.hypot(x - float(start_xy_mm[0]), y - float(start_xy_mm[1]))
    at_start = np.where((dist_start < 0.25) & (v_xy < 2.0))[0]
    if len(at_start) > 0:
        first_settled = int(at_start[0])
        moving_after = np.where((np.arange(n) > first_settled) & (v_xy > 2.0))[0]
        i0 = max(first_settled, int(moving_after[0]) - 2) if len(moving_after) > 0 else first_settled
        off_x = 0.0
        off_y = 0.0
    else:
        moving = np.where(v_xy > 2.0)[0]
        i0 = max(0, int(moving[0]) - 2) if len(moving) > 0 else 0
        off_x = float(start_xy_mm[0]) - float(x[i0])
        off_y = float(start_xy_mm[1]) - float(y[i0])

    all_moving = np.where(v_xy > 1.0)[0]
    if len(all_moving) > 0:
        t_last_move = float(t[int(all_moving[-1])])
        end_candidates = np.where(t <= t_last_move + 0.025)[0]
        i1 = int(end_candidates[-1]) + 1 if len(end_candidates) > 0 else n
    else:
        i1 = n
    return slice(i0, max(i0 + 4, i1)), off_x, off_y


def _estimate_xy_e_phase_lag_ms(
    t_s: np.ndarray,
    v_xy_mm_s: np.ndarray,
    e_vel_mm_s: np.ndarray | None,
) -> float:
    """Cross-correlation lag (ms) between XY speed envelope and extruder velocity."""
    if e_vel_mm_s is None or len(t_s) < 32:
        return 0.0
    dt = float(np.median(np.diff(t_s)))
    if dt <= 1e-9:
        return 0.0
    a = np.asarray(v_xy_mm_s, dtype=float)
    b = np.maximum(np.asarray(e_vel_mm_s, dtype=float), 0.0)
    if float(np.std(a)) < 1e-3 or float(np.std(b)) < 1e-3:
        return 0.0
    a_z = (a - float(np.mean(a))) / float(np.std(a))
    b_z = (b - float(np.mean(b))) / float(np.std(b))
    max_shift = min(len(a_z) // 4, max(1, int(round(0.050 / dt))))
    best_lag = 0
    best_corr = -1e18
    for lag in range(-max_shift, max_shift + 1):
        if lag >= 0:
            corr = float(np.dot(a_z[: len(a_z) - lag], b_z[lag:]))
        else:
            corr = float(np.dot(a_z[-lag:], b_z[: len(b_z) + lag]))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    return abs(float(best_lag) * dt * 1000.0)


def _evaluate_wire_run(
    wp: WireToPlantResult,
    job: TortureJob,
) -> SingleRunMetrics:
    """Slice active window from wire-to-plant result and run geometric + PA + sync audits."""
    filament_area = math.pi * (float(wp.extra.get("filament_diameter_mm", 1.75)) * 0.5) ** 2
    sl, off_x, off_y = _slice_active_job_window(wp, job.start_xy_mm)
    t_full = np.asarray(wp.t_s, dtype=float)[sl]
    t = t_full - float(t_full[0]) if len(t_full) > 0 else t_full
    x_cmd = np.asarray(wp.x_cmd_mm, dtype=float)[sl] + off_x
    y_cmd = np.asarray(wp.y_cmd_mm, dtype=float)[sl] + off_y
    x_act = np.asarray(wp.x_act_mm, dtype=float)[sl] + off_x
    y_act = np.asarray(wp.y_act_mm, dtype=float)[sl] + off_y
    vx = (
        np.asarray(wp.vx_cmd_mm_s, dtype=float)[sl]
        if wp.vx_cmd_mm_s is not None
        else np.gradient(x_cmd, t)
    )
    vy = (
        np.asarray(wp.vy_cmd_mm_s, dtype=float)[sl]
        if wp.vy_cmd_mm_s is not None
        else np.gradient(y_cmd, t)
    )
    v_xy = np.hypot(vx, vy)
    e_cmd = np.asarray(wp.e_cmd_mm, dtype=float)[sl] if wp.e_cmd_mm is not None else None
    e_vel = np.asarray(wp.e_vel_mm_s, dtype=float)[sl] if wp.e_vel_mm_s is not None else None

    # Active move duration (excluding trailing 25 ms settle tail)
    active_idx = np.where(v_xy > 1.0)[0]
    if len(active_idx) >= 2:
        job_dur = float(t[int(active_idx[-1])] - t[int(active_idx[0])])
    else:
        job_dur = float(t[-1] - t[0]) if len(t) >= 2 else 0.0

    geom: CornerDeviationAudit = audit_corner_deviation(
        x_act,
        y_act,
        job.reference_xy_mm,
        t_s=t,
    )
    ax_cmd = np.gradient(vx, t) if len(t) >= 3 else np.zeros_like(vx)
    ay_cmd = np.gradient(vy, t) if len(t) >= 3 else np.zeros_like(vy)
    traj = PlannerTrajectory(
        name=job.job_id,
        t_s=t,
        x_mm=x_cmd,
        y_mm=y_cmd,
        e_mm=e_cmd,
        vx_mm_s=vx,
        vy_mm_s=vy,
        ax_mm_s2=ax_cmd,
        ay_mm_s2=ay_cmd,
        reference_xy_mm=job.reference_xy_mm,
    )
    fpa = audit_follower_pa(traj, e_vmax_mm_s=150.0, e_amax_mm_s2=10_000.0)

    # Transient (25 ms) peak flow and true steady-cruise flow (excluding PA accel spikes where |a_e| is high)
    if e_vel is not None and len(e_vel) >= 5:
        dt_med = max(float(np.median(np.diff(t))), 1e-6)
        e_pos_vel = np.maximum(e_vel, 0.0)
        win_pk = max(1, int(round(0.025 / dt_med)))
        if win_pk > 1 and len(e_pos_vel) > win_pk:
            e_vel_pk = np.convolve(e_pos_vel, np.ones(win_pk, dtype=float) / float(win_pk), mode="valid")
        else:
            e_vel_pk = e_pos_vel
        peak_flow = float(np.max(e_vel_pk)) * filament_area

        # Smooth e_vel slightly (10 ms) and measure steady flow on constant-velocity cruise samples
        win_sm = max(1, int(round(0.010 / dt_med)))
        if win_sm > 1 and len(e_pos_vel) > win_sm:
            e_sm = np.convolve(e_pos_vel, np.ones(win_sm, dtype=float) / float(win_sm), mode="same")
        else:
            e_sm = e_pos_vel
        e_acc_abs = np.abs(np.gradient(e_sm, t)) if len(t) >= 3 else np.zeros_like(e_sm)
        v_xy_acc_abs = np.abs(np.gradient(v_xy, t)) if len(t) >= 3 else np.zeros_like(v_xy)
        cruise_mask = (e_sm > 0.5) & (e_acc_abs < 80.0) & (v_xy_acc_abs < 2000.0)
        if int(np.sum(cruise_mask)) >= 10:
            steady_flow = float(np.percentile(e_sm[cruise_mask], 95)) * filament_area
        else:
            steady_flow = peak_flow
    else:
        peak_flow = float(wp.thermal_cpap.peak_extrusion_flow_mm3_s)
        steady_flow = peak_flow

    phase_lag_ms = _estimate_xy_e_phase_lag_ms(t, v_xy, e_vel)

    e_final = float(wp.e_cmd_mm[-1]) if (wp.e_cmd_mm is not None and len(wp.e_cmd_mm) > 0) else 0.0
    extra_d = wp.extra or {}

    return SingleRunMetrics(
        passed=bool(wp.passed and wp.step_timing.passed and wp.corexy_sync.sync_ok and wp.missed_steps == 0),
        job_duration_s=job_dur,
        total_steps=int(wp.step_timing.total_steps),
        step_timing_ok=bool(wp.step_timing.passed),
        corexy_sync_ok=bool(wp.corexy_sync.sync_ok),
        ab_max_skew_ms=float(wp.corexy_sync.ab_max_time_skew_ms),
        min_step_interval_us=float(wp.step_timing.min_step_interval_us),
        stray_um=float(geom.stray_um),
        missed_um=float(geom.missed_um),
        worst_geom_err_um=float(geom.worst_geom_err_um),
        ringing_tail_um=float(geom.ringing_tail_um),
        peak_iq_a=float(wp.peak_iq_a),
        peak_vq_v=float(wp.peak_vq_v),
        missed_steps=int(wp.missed_steps),
        peak_flow_mm3_s=peak_flow,
        steady_flow_mm3_s=steady_flow,
        follower_pa=fpa,
        xy_e_phase_lag_ms=phase_lag_ms,
        t_s=t,
        x_cmd_mm=x_cmd,
        y_cmd_mm=y_cmd,
        x_act_mm=x_act,
        y_act_mm=y_act,
        v_xy_mm_s=v_xy,
        peak_frame_mode_um=float(extra_d.get("peak_frame_mode_um", 0.0)),
        viscoelastic_bead_rms_pct=float(extra_d.get("viscoelastic_bead_rms_pct", 0.0)),
        e_final_mm=e_final,
    )


def _machine_geometry(spec: Any) -> dict[str, float | int]:
    bx, by, bz = spec.kinematics.build_volume_mm
    return {**batch_geometry_kwargs(spec), "bed_x_mm": bx, "bed_y_mm": by, "bed_z_mm": bz}


def _build_ab_cfg_pair(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    max_x_accel: float = 50_000.0,
    max_y_accel: float = 35_000.0,
    max_motor_x_accel: float = 85_000.0,
    max_motor_y_accel: float = 85_000.0,
    max_extrude_flow: float = 50.0,
) -> tuple[str, str]:
    """Generate matched (Baseline Stock Kalico, Tuned Workstreams 1-3) batch configs."""
    common_feature_shapers = {
        "outer_wall_shaper_type_x": "smooth_flatness",
        "outer_wall_shaper_type_y": "smooth_flatness",
        "overhang_shaper_type_x": "smooth_flatness",
        "overhang_shaper_type_y": "smooth_flatness",
        "inner_wall_shaper_type_x": "smooth_mzv",
        "inner_wall_shaper_type_y": "smooth_mzv",
        "sparse_infill_shaper_type_x": "smooth_mzv",
        "sparse_infill_shaper_type_y": "smooth_mzv",
        "travel_shaper_type_x": "smooth_zv",
        "travel_shaper_type_y": "smooth_zv",
    }
    base_cfg = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=600.0,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=True,
        enable_cpap_lookahead=True,
        enable_belt_map=False,
        enable_gcode_arcs=True,
        arc_resolution_mm=1.0,
        arc_tolerance_mm=0.0,
        accel_envelope="diamond",
        scale_xy_accel=True,
        minimum_cruise_ratio=0.5,
        square_corner_velocity_mm_s=5.0,
        curve_junction_deviation_mm=0.0,
        input_shaper_blend_time_s=0.0,
        feature_shaper_blend_time_s=0.0,
        feature_overrides=common_feature_shapers,
        instantaneous_corner_velocity_mm_s=1.0,
        instantaneous_width_change_velocity_mm_s=None,
        max_extrude_flow_mm3_s=0.0,
        filament_lookahead_time_s=0.0,
        enable_force_move=True,
    )

    tuned_overrides = dict(common_feature_shapers)
    tuned_overrides["outer_wall_curve_junction_deviation"] = "0.015"
    tuned_overrides["outer_wall_curve_accel_ratio"] = "0.45"

    tuned_cfg = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=600.0,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=True,
        enable_cpap_lookahead=True,
        enable_belt_map=False,
        enable_gcode_arcs=True,
        arc_resolution_mm=1.0,
        arc_tolerance_mm=0.010,
        arc_min_segment_length_mm=0.20,
        accel_envelope="box",
        scale_xy_accel=True,
        max_motor_x_accel_mm_s2=max_motor_x_accel,
        max_motor_y_accel_mm_s2=max_motor_y_accel,
        preserve_xy_scv=True,
        minimum_cruise_ratio=0.15,
        square_corner_velocity_mm_s=5.0,
        curve_junction_deviation_mm=0.025,
        curve_accel_ratio=0.45,
        curve_max_angle_deg=45.0,
        input_shaper_blend_time_s=0.040,
        feature_shaper_blend_time_s=0.040,
        feature_overrides=tuned_overrides,
        instantaneous_corner_velocity_mm_s=1.0,
        instantaneous_width_change_velocity_mm_s=4.0,
        max_extrude_flow_mm3_s=max_extrude_flow,
        filament_lookahead_time_s=0.25,
        enable_force_move=True,
    )
    return base_cfg, tuned_cfg


def _strip_config_key(cfg_text: str, key: str) -> str:
    """Remove any line starting with ``<key>:`` from a generated printer.cfg."""
    prefix = f"{key}:"
    return "\n".join(
        ln for ln in cfg_text.splitlines() if not ln.lstrip().startswith(prefix)
    ) + "\n"


def _inject_printer_section_lines(cfg_text: str, extra_lines: Sequence[str]) -> str:
    """Insert additional ``[printer]`` config lines right after ``kinematics:``."""
    if not extra_lines:
        return cfg_text
    out: list[str] = []
    injected = False
    for ln in cfg_text.splitlines():
        out.append(ln)
        if not injected and ln.strip().startswith("kinematics:"):
            out.extend(extra_lines)
            injected = True
    return "\n".join(out) + "\n"


def _build_4b_cfg_triplet(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    max_x_accel: float = 50_000.0,
    max_y_accel: float = 35_000.0,
    max_extrude_flow: float = 50.0,
) -> tuple[str, str, str]:
    """Generate (linear baseline, blended ramp, bed-bounds spiral) 4B configs.

    All three enforce strict 0.4 mm nozzle cross-section checking (omitting the
    permissive ``max_extrude_cross_section: 50.0`` override so Kalico's default
    ``4 * nozzle_diameter^2 = 0.64 mm^2`` cap applies) and ``max_extrude_flow``.
    """
    common = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=600.0,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=True,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        max_extrude_flow_mm3_s=max_extrude_flow,
        enable_force_move=True,
    )
    strict_base = _strip_config_key(common, "max_extrude_cross_section")

    def _with_fw_ret(z_hop_type: str, blend_dist: float) -> str:
        fw = [
            "",
            "[firmware_retraction]",
            "retract_length: 1.0",
            "retract_speed: 35.0",
            "unretract_speed: 20.0",
            "z_hop_height: 0.4",
            f"z_hop_type: {z_hop_type}",
            f"retract_blend_dist: {blend_dist:.2f}",
            f"unretract_blend_dist: {blend_dist:.2f}",
        ]
        if z_hop_type == "ramp":
            fw.append("z_hop_ramp_slope: 0.25")
        elif z_hop_type == "spiral":
            fw.extend([
                "z_hop_spiral_radius: 0.4",
                "z_hop_spiral_angle: 360.0",
                "z_hop_spiral_segments: 8",
            ])
        return strict_base + "\n".join(fw) + "\n"

    return (
        _with_fw_ret("linear", 0.0),
        _with_fw_ret("ramp", 2.0),
        _with_fw_ret("spiral", 2.0),
    )


def _build_4d_cfg_triplet(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    high_accel: float = 70_000.0,
    high_motor_accel: float = 100_000.0,
    throttled_accel: float = 35_000.0,
    throttled_motor_accel: float = 50_000.0,
    max_velocity: float = 950.0,
) -> tuple[str, str, str]:
    """Generate (flat high accel, 4D taper + asymmetric brake, flat throttled) configs."""
    def _make(accel_xy: float, max_mot: float, extra_lines: Sequence[str]) -> str:
        cfg = generate_dual_ouroboros_batch_cfg(
            **(geometry or {}),
            f_x_hz=params.f_x_hz,
            f_y_hz=params.f_y_hz,
            max_x_accel_mm_s2=accel_xy,
            max_y_accel_mm_s2=accel_xy,
            max_velocity_mm_s=max_velocity,
            shaper_type_x="smooth_mzv",
            shaper_type_y="smooth_mzv",
            pa_model="linear",
            linear_advance=0.020,
            pa_smooth_time_s=0.020,
            enable_feature_accel=False,
            enable_cpap_lookahead=False,
            enable_belt_map=False,
            accel_envelope="box",
            max_motor_x_accel_mm_s2=max_mot,
            max_motor_y_accel_mm_s2=max_mot,
            minimum_cruise_ratio=0.15,
            enable_force_move=True,
        )
        return _inject_printer_section_lines(cfg, extra_lines)

    flat_high = _make(high_accel, high_motor_accel, ())
    taper_asym_4d = _make(
        high_accel,
        high_motor_accel,
        (
            "decel_accel_ratio: 1.35",
            "max_decel: 95000.0",
            "accel_taper_start_velocity: 350.0",
            f"accel_taper_end_velocity: {max_velocity:.1f}",
            "accel_taper_min_ratio: 0.45",
            "accel_taper_segments: 6",
        ),
    )
    flat_throttled = _make(throttled_accel, throttled_motor_accel, ())
    return flat_high, taper_asym_4d, flat_throttled


def _build_5a_cfg_pair(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    max_x_accel: float = 50_000.0,
    max_y_accel: float = 35_000.0,
    max_motor_x_accel: float = 85_000.0,
    max_motor_y_accel: float = 85_000.0,
    max_velocity: float = 600.0,
    square_corner_velocity: float = 12.0,
    shaped_corner_deviation_mm: float = 0.030,
    shaped_corner_min_accel_ratio: float = 0.40,
    shaped_corner_motor_accel_ratio: float = 0.60,
) -> tuple[str, str]:
    """Generate (Stock Baseline, Track 5A shaped_corner) batch configs for FOC."""
    base_cfg = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        accel_envelope="box",
        max_motor_x_accel_mm_s2=max_motor_x_accel,
        max_motor_y_accel_mm_s2=max_motor_y_accel,
        minimum_cruise_ratio=0.15,
        square_corner_velocity_mm_s=square_corner_velocity,
        enable_force_move=True,
    )
    tuned_cfg = _inject_printer_section_lines(
        base_cfg,
        (
            f"shaped_corner_deviation: {shaped_corner_deviation_mm:.4f}",
            f"shaped_corner_min_accel_ratio: {shaped_corner_min_accel_ratio:.3f}",
            f"shaped_corner_motor_accel_ratio: {shaped_corner_motor_accel_ratio:.3f}",
        ),
    )
    return base_cfg, tuned_cfg


def _build_5a_lowfreq_2wd_cfg_pair(
    *,
    f_x_hz: float = 48.0,
    f_y_hz: float = 38.0,
    max_x_accel: float = 10_000.0,
    max_y_accel: float = 6_000.0,
    max_velocity: float = 350.0,
    square_corner_velocity: float = 10.0,
    shaped_corner_deviation_mm: float = 0.035,
    shaped_corner_min_accel_ratio: float = 0.50,
    shaped_corner_motor_accel_ratio: float = 0.60,
) -> tuple[str, str]:
    """Generate (Baseline, Track 5A) batch configs for a low-freq 2WD CoreXY stepper printer."""
    base_cfg = generate_dual_ouroboros_batch_cfg(
        f_x_hz=f_x_hz,
        f_y_hz=f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="mzv",
        shaper_type_y="ei",
        pa_model="linear",
        linear_advance=0.030,
        pa_smooth_time_s=0.025,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        accel_envelope="diamond",
        minimum_cruise_ratio=0.25,
        square_corner_velocity_mm_s=square_corner_velocity,
        enable_force_move=True,
    )
    tuned_cfg = _inject_printer_section_lines(
        base_cfg,
        (
            f"shaped_corner_deviation: {shaped_corner_deviation_mm:.4f}",
            f"shaped_corner_min_accel_ratio: {shaped_corner_min_accel_ratio:.3f}",
            f"shaped_corner_motor_accel_ratio: {shaped_corner_motor_accel_ratio:.3f}",
        ),
    )
    return base_cfg, tuned_cfg


def _inject_section_lines(
    cfg_text: str, section_header: str, extra_lines: Sequence[str]
) -> str:
    """Insert lines right after ``section_header`` (or append a new section if missing)."""
    if not extra_lines:
        return cfg_text
    out: list[str] = []
    injected = False
    for ln in cfg_text.splitlines():
        out.append(ln)
        if not injected and ln.strip() == section_header:
            out.extend(extra_lines)
            injected = True
    if not injected:
        out.append("")
        out.append(section_header)
        out.extend(extra_lines)
    return "\n".join(out) + "\n"


def _build_5c_foc_cfg_quad(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    max_x_accel: float = 80_000.0,
    max_y_accel: float = 50_000.0,
    max_velocity: float = 400.0,
) -> tuple[str, str, str, str]:
    """Generate (Baseline, Track 5C net toolhead, Naive motor-only, Track 5A slowdown) FOC cfgs."""
    base_cfg = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        enable_gcode_arcs=True,
        arc_resolution_mm=1.0,
        arc_tolerance_mm=0.010,
        arc_min_segment_length_mm=0.15,
        accel_envelope="box",
        max_motor_x_accel_mm_s2=120_000.0,
        max_motor_y_accel_mm_s2=120_000.0,
        minimum_cruise_ratio=0.0,
        curve_junction_deviation_mm=0.025,
        curve_accel_ratio=0.80,
        enable_force_move=True,
    )
    base_cfg = _inject_section_lines(
        base_cfg,
        "[input_shaper]",
        (
            f"damping_ratio_x: {params.zeta_x:.4f}",
            f"damping_ratio_y: {params.zeta_y:.4f}",
        ),
    )
    tuned_cfg = _inject_section_lines(
        base_cfg,
        "[gcode_arcs]",
        (
            "shaper_pre_expand: True",
            "shaper_pre_expand_include_belt: True",
        ),
    )
    naive_cfg = _inject_section_lines(
        base_cfg,
        "[gcode_arcs]",
        (
            "shaper_pre_expand: True",
            "shaper_pre_expand_include_belt: False",
        ),
    )
    slow_5a_cfg = _inject_printer_section_lines(
        base_cfg,
        ("shaped_corner_deviation: 0.025",),
    )
    return base_cfg, tuned_cfg, naive_cfg, slow_5a_cfg


def _build_5c_lowfreq_2wd_cfg_quad(
    *,
    f_x_hz: float = 55.7,
    f_y_hz: float = 38.8,
    zeta_x: float = 0.055,
    zeta_y: float = 0.050,
    max_x_accel: float = 12_000.0,
    max_y_accel: float = 7_000.0,
    max_velocity: float = 300.0,
) -> tuple[str, str, str, str]:
    """Generate (Baseline, Track 5C net toolhead, Naive motor-only, Track 5A slowdown) 2WD cfgs."""
    base_cfg = generate_dual_ouroboros_batch_cfg(
        f_x_hz=f_x_hz,
        f_y_hz=f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.030,
        pa_smooth_time_s=0.025,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        enable_gcode_arcs=True,
        arc_resolution_mm=1.0,
        arc_tolerance_mm=0.010,
        arc_min_segment_length_mm=0.15,
        accel_envelope="diamond",
        minimum_cruise_ratio=0.0,
        curve_junction_deviation_mm=0.025,
        curve_accel_ratio=0.80,
        enable_force_move=True,
    )
    base_cfg = _inject_section_lines(
        base_cfg,
        "[input_shaper]",
        (
            f"damping_ratio_x: {zeta_x:.4f}",
            f"damping_ratio_y: {zeta_y:.4f}",
        ),
    )
    tuned_cfg = _inject_section_lines(
        base_cfg,
        "[gcode_arcs]",
        (
            "shaper_pre_expand: True",
            "shaper_pre_expand_include_belt: True",
        ),
    )
    naive_cfg = _inject_section_lines(
        base_cfg,
        "[gcode_arcs]",
        (
            "shaper_pre_expand: True",
            "shaper_pre_expand_include_belt: False",
        ),
    )
    slow_5a_cfg = _inject_printer_section_lines(
        base_cfg,
        ("shaped_corner_deviation: 0.025",),
    )
    return base_cfg, tuned_cfg, naive_cfg, slow_5a_cfg


def _build_scurve_c2_cfg_triplet(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    max_x_accel: float = 40_000.0,
    max_y_accel: float = 40_000.0,
    max_velocity: float = 400.0,
    spline_tol_mm: float = 0.015,
    max_jerk_mm_s3: float = 50_000_000.0,
) -> tuple[str, str, str]:
    """Generate (Stock Trap, C^2 Corner-Spline, Global C^2 S-Curve + Spline) FOC cfgs."""
    common_kw: dict[str, Any] = dict(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        damping_ratio_x=params.zeta_x,
        damping_ratio_y=params.zeta_y,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="smooth_flatness",
        shaper_type_y="smooth_flatness",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        accel_envelope="box",
        max_motor_x_accel_mm_s2=80_000.0,
        max_motor_y_accel_mm_s2=80_000.0,
        minimum_cruise_ratio=0.0,
        square_corner_velocity_mm_s=5.0,
        enable_force_move=True,
    )
    cfg_base = generate_dual_ouroboros_batch_cfg(**common_kw)
    cfg_spline = generate_dual_ouroboros_batch_cfg(
        **common_kw,
        corner_spline_tolerance_mm=spline_tol_mm,
    )
    cfg_global_c2 = generate_dual_ouroboros_batch_cfg(
        **common_kw,
        corner_spline_tolerance_mm=spline_tol_mm,
        max_jerk_mm_s3=max_jerk_mm_s3,
        scurve_enabled=True,
    )
    return cfg_base, cfg_spline, cfg_global_c2


def _build_scurve_c2_2wd_cfg_pair(
    *,
    f_x_hz: float = 60.0,
    f_y_hz: float = 45.0,
    max_x_accel: float = 12_000.0,
    max_y_accel: float = 10_000.0,
    max_velocity: float = 300.0,
    spline_tol_mm: float = 0.015,
) -> tuple[str, str]:
    """Generate (Baseline MZV Trap, C^2 Corner-Spline MZV) 2WD stepper cfgs."""
    common_kw: dict[str, Any] = dict(
        f_x_hz=f_x_hz,
        f_y_hz=f_y_hz,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="mzv",
        shaper_type_y="mzv",
        pa_model="linear",
        linear_advance=0.030,
        pa_smooth_time_s=0.025,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        accel_envelope="diamond",
        minimum_cruise_ratio=0.0,
        square_corner_velocity_mm_s=5.0,
        enable_force_move=True,
    )
    return (
        generate_dual_ouroboros_batch_cfg(**common_kw),
        generate_dual_ouroboros_batch_cfg(**common_kw, corner_spline_tolerance_mm=spline_tol_mm),
    )


def _build_state_shape_cfg_pair(
    params: PlantParams,
    *,
    geometry: dict[str, float | int] | None = None,
    max_x_accel: float = 40_000.0,
    max_y_accel: float = 35_000.0,
    max_velocity: float = 350.0,
) -> tuple[str, str]:
    """Generate (Stock smooth_mzv, Full State+Shape FEA Map + Cross-Coupling + Shape-Aware) cfgs."""
    base_cfg = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        damping_ratio_x=params.zeta_x,
        damping_ratio_y=params.zeta_y,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="smooth_mzv",
        shaper_type_y="smooth_mzv",
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=False,
        enable_shape_aware_shaping=False,
        accel_envelope="box",
        max_motor_x_accel_mm_s2=80_000.0,
        max_motor_y_accel_mm_s2=80_000.0,
        minimum_cruise_ratio=0.0,
        square_corner_velocity_mm_s=5.0,
        enable_force_move=True,
    )
    tuned_cfg = generate_dual_ouroboros_batch_cfg(
        **(geometry or {}),
        f_x_hz=params.f_x_hz,
        f_y_hz=params.f_y_hz,
        damping_ratio_x=params.zeta_x,
        damping_ratio_y=params.zeta_y,
        max_x_accel_mm_s2=max_x_accel,
        max_y_accel_mm_s2=max_y_accel,
        max_velocity_mm_s=max_velocity,
        shaper_type_x="smooth_flatness",
        shaper_type_y="smooth_flatness",
        input_shaper_blend_time_s=0.020,
        pa_model="linear",
        linear_advance=0.025,
        pa_smooth_time_s=0.020,
        enable_feature_accel=False,
        enable_cpap_lookahead=False,
        enable_belt_map=True,
        time_scale_shapers=True,
        corexy_cross_coupling_gain=float(params.corexy_cross_coupling_gain),
        belt_map_x_points=params.fea_x_points_mm,
        belt_map_y_points=params.fea_y_points_mm,
        belt_map_freq_x_grid=params.fea_freq_x_grid_hz,
        belt_map_freq_y_grid=params.fea_freq_y_grid_hz,
        enable_shape_aware_shaping=True,
        shape_aware_overrides={
            "robust_shaper_type_x": "smooth_dual_flatness",
            "robust_shaper_type_y": "smooth_dual_flatness",
            "blend_time": 0.020,
        },
        accel_envelope="box",
        max_motor_x_accel_mm_s2=80_000.0,
        max_motor_y_accel_mm_s2=80_000.0,
        minimum_cruise_ratio=0.0,
        square_corner_velocity_mm_s=5.0,
        enable_force_move=True,
    )
    return base_cfg, tuned_cfg


def _measure_hole_radial_stats(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    center_xy: tuple[float, float] = _TRACK5C_HOLE_R15_CENTER_XY,
    radius_mm: float = _TRACK5C_HOLE_R15_RADIUS_MM,
    trim_frac: float = 0.14,
) -> tuple[float, float]:
    """Return ``(mean_dr_um, max_abs_dr_um)`` on the longest contiguous hole arc."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    xa = np.asarray(x_mm, dtype=float)
    ya = np.asarray(y_mm, dtype=float)
    if xa.size < 12 or ya.size != xa.size:
        return 0.0, 0.0
    r = np.hypot(xa - cx, ya - cy)
    mask = np.abs(r - radius_mm) < max(0.30 * radius_mm, 0.35)
    idx = np.flatnonzero(mask)
    if idx.size < 12:
        return 0.0, 0.0
    breaks = np.where(np.diff(idx) > 25)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, idx.size]
    best = int(np.argmax(ends - starts))
    seg = idx[starts[best] : ends[best]]
    cut = int(seg.size * trim_frac)
    if seg.size - 2 * cut >= 10:
        seg = seg[cut : seg.size - cut]
    dr_um = (r[seg] - radius_mm) * 1000.0
    return float(np.mean(dr_um)), float(np.max(np.abs(dr_um)))


def _measure_circle_shrinkage_um(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    center_xy: tuple[float, float] = _SHAPED_CORNER_CIRCLE_CENTER_XY,
    radius_mm: float = _SHAPED_CORNER_CIRCLE_RADIUS_MM,
) -> float:
    """Measure median radial shrinkage (µm) on the isolated R=1.5 mm circle arc."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    xa = np.asarray(x_mm, dtype=float)
    ya = np.asarray(y_mm, dtype=float)
    r = np.hypot(xa - cx, ya - cy)
    # Exclude the entry/exit seam on the left (x <= cx - 0.85 * R)
    mask = (xa > cx - 0.85 * radius_mm) & (r >= 0.45 * radius_mm) & (r <= 1.55 * radius_mm)
    if int(np.sum(mask)) < 8:
        return 0.0
    r_med = float(np.median(r[mask]))
    return max(0.0, (radius_mm - r_med) * 1000.0)


# ---------------------------------------------------------------------------
# Nonlinear Per-Span Belt + Yaw-Racking Diagonal Stress Bridge
# ---------------------------------------------------------------------------


def _wire_to_sil_trajectory(
    metrics: SingleRunMetrics,
    *,
    label: str,
    shift_xy_mm: tuple[float, float] = (0.0, 0.0),
    dt_s: float = 1.0e-4,
    max_duration_s: float = 0.60,
) -> SilTrajectory:
    """Convert decoded real-wire XY command trajectory into a uniform ``SilTrajectory``."""
    t_src = np.asarray(metrics.t_s, dtype=float)
    x_src = np.asarray(metrics.x_cmd_mm, dtype=float) + float(shift_xy_mm[0])
    y_src = np.asarray(metrics.y_cmd_mm, dtype=float) + float(shift_xy_mm[1])
    t_end = min(float(t_src[-1]), float(max_duration_s)) if len(t_src) > 1 else 0.05
    n_pts = max(8, int(round(t_end / dt_s)) + 1)
    t_u = np.linspace(0.0, t_end, n_pts)
    x_u = np.interp(t_u, t_src, x_src)
    y_u = np.interp(t_u, t_src, y_src)
    vx_u = np.gradient(x_u, dt_s)
    vy_u = np.gradient(y_u, dt_s)
    ax_u = np.gradient(vx_u, dt_s)
    ay_u = np.gradient(vy_u, dt_s)
    return SilTrajectory(
        t_s=t_u,
        pos_xy_mm=np.column_stack([x_u, y_u]),
        vel_xy_mm_s=np.column_stack([vx_u, vy_u]),
        acc_xy_mm_s2=np.column_stack([ax_u, ay_u]),
        move_end_s=max(0.01, t_end - 0.025),
        label=label,
    )


def run_box_diagonal_belt_stress(
    spec: Any,
    baseline_metrics: SingleRunMetrics,
    tuned_metrics: SingleRunMetrics,
) -> list[BeltDiagonalStressCase]:
    """Feed real klippy.py diamond vs box wire trajectories into nonlinear per-span belt + yaw-racking physics."""
    cases: list[BeltDiagonalStressCase] = []
    cfg = BeltSilConfig(
        tracking_mode="foc_torque",
        awd_torque_sharing="span_weighted",
        use_belt_inverse_ff=True,
        use_kalico_smoother=False,  # trajectory is already shaped by real Kalico kin_shaper.c!
        dt_s=1.0e-4,
    )
    configs = [
        ("diamond_center", "diamond", "bed_center", baseline_metrics, (0.0, 0.0)),
        ("box_center", "box", "bed_center", tuned_metrics, (0.0, 0.0)),
        ("box_corner_FL", "box", "off_center_FL", tuned_metrics, (-75.0, -75.0)),
    ]
    for label, env, region, metrics, shift in configs:
        sil_traj = _wire_to_sil_trajectory(
            metrics,
            label=label,
            shift_xy_mm=shift,
            dt_s=1.0e-4,
            max_duration_s=0.60,
        )
        res = run_belt_sil(spec, sil_traj, config=cfg)
        case_ok = (
            not res.any_slack
            and not res.any_tooth_jump
            and res.min_span_tension_n > 1.0
            and math.isfinite(res.peak_nozzle_error_with_yaw_um)
        )
        cases.append(
            BeltDiagonalStressCase(
                label=label,
                envelope=env,
                bed_region=region,
                min_span_tension_n=float(res.min_span_tension_n),
                max_span_tension_n=float(res.max_span_tension_n),
                any_slack=bool(res.any_slack),
                any_tooth_jump=bool(res.any_tooth_jump),
                peak_flap_um=float(res.peak_flap_um),
                peak_yaw_error_um=float(res.yaw_racking.peak_nozzle_yaw_error_um),
                peak_nozzle_error_with_yaw_um=float(res.peak_nozzle_error_with_yaw_um),
                peak_iq_a=float(res.peak_iq_a),
                peak_vq_v=float(res.peak_vq_v),
                passed=case_ok,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 4-Printer CoreXY Fleet Stress (Open-Loop Steppers + Closed-Loop FOC + ±5% Mistuning)
# ---------------------------------------------------------------------------


def run_planner_fleet_stress(
    kalico_repo: str | pathlib.Path,
    *,
    printsim_root: str | pathlib.Path | None = None,
    spec_paths: Sequence[str | pathlib.Path] | None = None,
) -> list[FleetPrinterStressResult]:
    """Run real klippy.py Baseline vs Tuned ``mixed_geometry_shell`` across the 4-printer CoreXY fleet."""
    from printsim.schema.printer import PrinterSpec

    repo_root = (
        pathlib.Path(printsim_root)
        if printsim_root is not None
        else RESOURCE_ROOT
    )
    specs_to_run = list(spec_paths) if spec_paths is not None else [repo_root / s for s in SERVAL_FLEET_SPECS]
    job = _build_mixed_geometry_shell_job()
    results: list[FleetPrinterStressResult] = []

    for sp in specs_to_run:
        sp_path = pathlib.Path(sp)
        if not sp_path.is_file():
            raise FileNotFoundError(sp_path)
        spec = PrinterSpec.from_yaml(sp_path)
        params = PlantParams.from_printer_spec(spec)
        stepper = StepperDriveParams.from_printer_spec(spec)
        is_foc = spec.kinematics.drive_type == "foc_servo"
        drive_type = "foc_closed_loop" if is_foc else "open_loop_stepper"

        # Choose realistic per-printer accelerations so open-loop machines are tested at
        # real printable limits (not Ouroboros 80k limits!) while exercising box + curve_jd.
        if drive_type == "foc_closed_loop":
            ax_lim, ay_lim = 45_000.0, 32_000.0
            mot_lim = 75_000.0
        else:
            # Conservative open-loop stepper envelope (~12k-20k mm/s^2 scaled by AWD vs 2WD)
            awd_scale = 1.6 if stepper.motors_per_belt >= 2 else 1.0
            ax_lim = 14_000.0 * awd_scale
            ay_lim = 10_000.0 * awd_scale
            mot_lim = 24_000.0 * awd_scale

        base_cfg, tuned_cfg = _build_ab_cfg_pair(
            params,
            geometry=_machine_geometry(spec),
            max_x_accel=ax_lim,
            max_y_accel=ay_lim,
            max_motor_x_accel=mot_lim,
            max_motor_y_accel=mot_lim,
        )
        wp_cfg = WirePlantConfig(dt_plant_s=1.0 / 5_000.0)
        wp_base = replay_klippy_batch_to_plant(
            kalico_repo, base_cfg, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
        )
        wp_tuned = replay_klippy_batch_to_plant(
            kalico_repo, tuned_cfg, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
        )
        m_base = _evaluate_wire_run(wp_base, job)
        m_tuned = _evaluate_wire_run(wp_tuned, job)

        # Replay the real decoded wire trajectories into the printer's own drive plant
        # (open_loop_stepper or foc_closed_loop) at nominal AND ±5% belt mistuning!
        sim_b = simulate_2d_trajectory_on_plant(
            params,
            m_base.t_s,
            m_base.x_cmd_mm,
            m_base.y_cmd_mm,
            drive_type=drive_type,
            stepper=stepper,
            spatial_stiffness=True,
        )
        sim_t = simulate_2d_trajectory_on_plant(
            params,
            m_tuned.t_s,
            m_tuned.x_cmd_mm,
            m_tuned.y_cmd_mm,
            drive_type=drive_type,
            stepper=stepper,
            spatial_stiffness=True,
        )
        aud_b = audit_corner_deviation(sim_b.x_load_mm, sim_b.y_load_mm, job.reference_xy_mm, t_s=sim_b.t_s)
        aud_t = audit_corner_deviation(sim_t.x_load_mm, sim_t.y_load_mm, job.reference_xy_mm, t_s=sim_t.t_s)

        worst_mistuned = aud_t.worst_geom_err_um
        any_missed = bool(sim_t.missed_step_detected)
        peak_trq = float(sim_t.peak_torque_util_pct)
        for df in (-0.05, 0.05):
            sim_m = simulate_2d_trajectory_on_plant(
                params,
                m_tuned.t_s,
                m_tuned.x_cmd_mm,
                m_tuned.y_cmd_mm,
                drive_type=drive_type,
                stepper=stepper,
                df_x_frac=df,
                df_y_frac=df,
                spatial_stiffness=True,
            )
            aud_m = audit_corner_deviation(
                sim_m.x_load_mm, sim_m.y_load_mm, job.reference_xy_mm, t_s=sim_m.t_s
            )
            worst_mistuned = max(worst_mistuned, aud_m.worst_geom_err_um)
            any_missed = any_missed or bool(sim_m.missed_step_detected)
            peak_trq = max(peak_trq, float(sim_m.peak_torque_util_pct))

        t_saved = (1.0 - m_tuned.job_duration_s / max(m_base.job_duration_s, 1e-6)) * 100.0
        printer_ok = (
            m_base.passed
            and m_tuned.passed
            and not any_missed
            and t_saved > 0.0
            and math.isfinite(worst_mistuned)
        )
        results.append(
            FleetPrinterStressResult(
                printer_name=params.name,
                spec_path=str(sp_path.name),
                drive_type=drive_type,
                passed=printer_ok,
                baseline_duration_s=m_base.job_duration_s,
                tuned_duration_s=m_tuned.job_duration_s,
                time_saved_pct=t_saved,
                baseline_worst_err_um=aud_b.worst_geom_err_um,
                tuned_worst_err_um=aud_t.worst_geom_err_um,
                tuned_mistuned_worst_err_um=worst_mistuned,
                tuned_peak_torque_util_pct=peak_trq,
                missed_steps_detected=any_missed,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Main A/B Bench Runner & Visual HTML/SVG Report
# ---------------------------------------------------------------------------


def run_planner_ab_bench(
    spec_or_path: Any,
    kalico_repo: str | pathlib.Path,
    *,
    include_belt_stress: bool = True,
    include_fleet_stress: bool = False,
    include_mpc_lookahead: bool = True,
    dt_plant_s: float = 1.0 / 25_000.0,
    report_html_path: str | pathlib.Path | None = None,
) -> PlannerABBenchReport:
    """Replay the A/B corpus at motor-loop resolution unless explicitly overridden.

    The optional fleet screen has its own 5 kHz sampling rate. Coarse intervals
    change the sampled peak errors and current control response of the corpus.
    """
    if not math.isfinite(dt_plant_s) or dt_plant_s <= 0:
        raise ValueError("dt_plant_s must be positive and finite")
    from printsim.schema.printer import PrinterSpec

    root = pathlib.Path(kalico_repo).expanduser().resolve()
    if not is_klippy_batch_available(root):
        raise FileNotFoundError(f"Kalico klippy.py not found under {root}")

    spec = (
        spec_or_path
        if isinstance(spec_or_path, PrinterSpec)
        else PrinterSpec.from_yaml(pathlib.Path(spec_or_path))
    )
    params = PlantParams.from_printer_spec(spec)
    stepper_params = StepperDriveParams.from_printer_spec(spec)
    geometry = _machine_geometry(spec)
    base_cfg, tuned_cfg = _build_ab_cfg_pair(params, geometry=geometry)
    cfg_4b_linear, cfg_4b_ramp, cfg_4b_spiral = _build_4b_cfg_triplet(params, geometry=geometry)
    cfg_4d_high, cfg_4d_taper, cfg_4d_throttled = _build_4d_cfg_triplet(params, geometry=geometry)
    cfg_5a_base, cfg_5a_tuned = _build_5a_cfg_pair(params, geometry=geometry)
    cfg_5a_2wd_base, cfg_5a_2wd_tuned = _build_5a_lowfreq_2wd_cfg_pair()
    cfg_5c_base, cfg_5c_tuned, cfg_5c_naive, cfg_5c_slow5a = _build_5c_foc_cfg_quad(params, geometry=geometry)
    cfg_5c_2wd_base, cfg_5c_2wd_tuned, cfg_5c_2wd_naive, cfg_5c_2wd_slow5a = (
        _build_5c_lowfreq_2wd_cfg_quad()
    )
    cfg_c2_base, cfg_c2_spline, cfg_c2_global = _build_scurve_c2_cfg_triplet(params, geometry=geometry)
    cfg_c2_2wd_base, cfg_c2_2wd_spline = _build_scurve_c2_2wd_cfg_pair()
    cfg_ss_base, cfg_ss_tuned = _build_state_shape_cfg_pair(params, geometry=geometry)
    corpus = build_planner_torture_corpus()
    wp_cfg = WirePlantConfig(dt_plant_s=dt_plant_s)

    job_results: list[JobABComparison] = []
    mixed_pair: tuple[SingleRunMetrics, SingleRunMetrics] | None = None

    for job in corpus:
        extra_checks: dict[str, Any] = {}
        extra_ok = True
        notes: list[str] = []

        if job.job_id == "blended_retract_ramp_seams":
            wp_base = replay_klippy_batch_to_plant(
                root, cfg_4b_linear, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, cfg_4b_ramp, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_spiral = replay_klippy_batch_to_plant(
                root, cfg_4b_spiral, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
            m_spiral = _evaluate_wire_run(wp_spiral, job)
        elif job.job_id == "high_speed_taper_asymmetric_brake":
            wp_base = replay_klippy_batch_to_plant(
                root, cfg_4d_high, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, cfg_4d_taper, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_throttled = replay_klippy_batch_to_plant(
                root, cfg_4d_throttled, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
            m_throttled = _evaluate_wire_run(wp_throttled, job)
        elif job.job_id == "shaped_corner_precision_pareto":
            wp_base = replay_klippy_batch_to_plant(
                root, cfg_5a_base, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, cfg_5a_tuned, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
        elif job.job_id == "track5c_arc_pre_expand_holes":
            wp_base = replay_klippy_batch_to_plant(
                root, cfg_5c_base, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, cfg_5c_tuned, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_naive = replay_klippy_batch_to_plant(
                root, cfg_5c_naive, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_slow5a = replay_klippy_batch_to_plant(
                root, cfg_5c_slow5a, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
            m_naive = _evaluate_wire_run(wp_naive, job)
            m_slow5a = _evaluate_wire_run(wp_slow5a, job)
        elif job.job_id == "scurve_c2_corner_spline_pareto":
            # Ensure a real sub-shaper structural frame mode is active for frame-rocking audit
            c2_params = (
                params
                if (params.frame_mode_freq_hz > 0.0 and max(params.frame_mode_share_x, params.frame_mode_share_y) >= 0.02)
                else dataclasses.replace(
                    params,
                    frame_mode_freq_hz=65.0,
                    frame_mode_damping=0.03,
                    frame_mode_share_x=0.06,
                    frame_mode_share_y=0.08,
                )
            )
            c2_wp_cfg = dataclasses.replace(wp_cfg, include_frame_mode=True, melt_lag_tau_s=0.025)
            wp_base = replay_klippy_batch_to_plant(
                root, cfg_c2_base, job.gcode_text, params=c2_params, config=c2_wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, cfg_c2_spline, job.gcode_text, params=c2_params, config=c2_wp_cfg, plant_mode="foc"
            )
            wp_global_c2 = replay_klippy_batch_to_plant(
                root, cfg_c2_global, job.gcode_text, params=c2_params, config=c2_wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
            m_global_c2 = _evaluate_wire_run(wp_global_c2, job)
        elif job.job_id == "state_shape_full_stack_pareto":
            # Spatial 3D FEA frequency map + CoreXY cross-coupling plant (fallback synthetic ±6% if spec lacks workspace_frf)
            ss_params = params
            if not ss_params.fea_freq_x_grid_hz or not ss_params.fea_freq_y_grid_hz:
                bx = ss_params.x_max_mm
                by = ss_params.y_max_mm
                ss_params = dataclasses.replace(
                    ss_params,
                    fea_x_points_mm=(20.0, 0.5 * bx, bx - 20.0),
                    fea_y_points_mm=(20.0, 0.5 * by, by - 20.0),
                    fea_freq_x_grid_hz=(
                        (ss_params.f_x_hz * 0.94, ss_params.f_x_hz * 0.97, ss_params.f_x_hz * 0.94),
                        (ss_params.f_x_hz * 0.97, ss_params.f_x_hz, ss_params.f_x_hz * 0.97),
                        (ss_params.f_x_hz * 0.94, ss_params.f_x_hz * 0.97, ss_params.f_x_hz * 0.94),
                    ),
                    fea_freq_y_grid_hz=(
                        (ss_params.f_y_hz * 1.05, ss_params.f_y_hz * 1.05, ss_params.f_y_hz * 1.05),
                        (ss_params.f_y_hz, ss_params.f_y_hz, ss_params.f_y_hz),
                        (ss_params.f_y_hz * 0.94, ss_params.f_y_hz * 0.94, ss_params.f_y_hz * 0.94),
                    ),
                    corexy_cross_coupling_gain=max(ss_params.corexy_cross_coupling_gain, 0.10),
                )
                cfg_ss_base_eff, cfg_ss_tuned_eff = _build_state_shape_cfg_pair(ss_params)
            else:
                cfg_ss_base_eff, cfg_ss_tuned_eff = cfg_ss_base, cfg_ss_tuned
            ss_wp_cfg = dataclasses.replace(
                wp_cfg,
                include_frame_mode=True,
                use_spatial_fea_stiffness=True,
                include_corexy_cross_coupling=True,
                bed_origin_xy_mm=job.start_xy_mm,
            )
            wp_base = replay_klippy_batch_to_plant(
                root, cfg_ss_base_eff, job.gcode_text, params=ss_params, config=ss_wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, cfg_ss_tuned_eff, job.gcode_text, params=ss_params, config=ss_wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
            ss_spatial_active = bool((wp_tuned.extra or {}).get("spatial_fea_stiffness_active", False))
        else:
            wp_base = replay_klippy_batch_to_plant(
                root, base_cfg, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            wp_tuned = replay_klippy_batch_to_plant(
                root, tuned_cfg, job.gcode_text, params=params, config=wp_cfg, plant_mode="foc"
            )
            m_base = _evaluate_wire_run(wp_base, job)
            m_tuned = _evaluate_wire_run(wp_tuned, job)
            if job.job_id == "mixed_geometry_shell":
                mixed_pair = (m_base, m_tuned)

        t_saved = (1.0 - m_tuned.job_duration_s / max(m_base.job_duration_s, 1e-6)) * 100.0
        speedup = m_base.job_duration_s / max(m_tuned.job_duration_s, 1e-6)
        geom_delta = m_tuned.worst_geom_err_um - m_base.worst_geom_err_um
        ring_delta = m_tuned.ringing_tail_um - m_base.ringing_tail_um

        flow_ok = True
        if job.max_expected_flow_mm3_s is not None:
            # Verify steady-cruise volumetric flow respects max_extrude_flow cap
            # (within 8% tolerance for finite-window PA edge overlap)
            flow_ok = m_tuned.steady_flow_mm3_s <= job.max_expected_flow_mm3_s * 1.08
            if not flow_ok:
                notes.append(
                    f"Tuned steady flow {m_tuned.steady_flow_mm3_s:.1f} exceeded cap {job.max_expected_flow_mm3_s:.1f} mm^3/s"
                )
        if m_tuned.xy_e_phase_lag_ms > 20.0:
            notes.append(f"Elevated XY-E phase lag: {m_tuned.xy_e_phase_lag_ms:.1f} ms")

        if job.job_id == "blended_retract_ramp_seams":
            # Workstream 4B Pareto assertions:
            # 1) ramp + retract_blend_dist cuts duration >= 5%
            # 2) no contour regression vs linear Z-hop (<= 15 um tolerance)
            # 3) bed-bounds-safe spiral Z-hop passes with zero extruder/bounds errors
            ramp_fast_ok = t_saved >= 5.0
            contour_ok = geom_delta <= 15.0
            spiral_ok = bool(m_spiral.passed and m_spiral.missed_steps == 0)
            if not ramp_fast_ok:
                notes.append(f"4B ramp time savings {t_saved:.2f}% < 5.0% floor")
            if not contour_ok:
                notes.append(f"4B ramp contour regression {geom_delta:+.1f} um > 15.0 um")
            if not spiral_ok:
                notes.append("4B bed-bounds spiral Z-hop replay failed")
            extra_ok = ramp_fast_ok and contour_ok and spiral_ok
            extra_checks = {
                "strict_nozzle_cross_section_enforced": True,
                "min_time_saved_pct_required": 5.0,
                "contour_delta_um": round(geom_delta, 3),
                "spiral_passed": spiral_ok,
                "spiral_duration_s": round(m_spiral.job_duration_s, 5),
                "spiral_total_steps": int(m_spiral.total_steps),
                "spiral_missed_steps": int(m_spiral.missed_steps),
            }
        elif job.job_id == "high_speed_taper_asymmetric_brake":
            # Workstream 4D Pareto assertions:
            # 1) 4D reduces peak motor voltage Vq vs flat high accel
            # 2) 4D runs strictly faster than flat throttled accel
            # 3) Open-loop stepper plant replay completes with zero missed steps
            sim_stepper = simulate_2d_trajectory_on_plant(
                params,
                m_tuned.t_s,
                m_tuned.x_cmd_mm,
                m_tuned.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=stepper_params,
                spatial_stiffness=True,
            )
            vq_reduced_ok = m_tuned.peak_vq_v < m_base.peak_vq_v
            faster_than_throttled_ok = m_tuned.job_duration_s < m_throttled.job_duration_s
            stepper_ok = not bool(sim_stepper.missed_step_detected)
            throttled_ok = bool(m_throttled.passed)
            if not vq_reduced_ok:
                notes.append(
                    f"4D peak Vq {m_tuned.peak_vq_v:.2f} V did not improve over flat high {m_base.peak_vq_v:.2f} V"
                )
            if not faster_than_throttled_ok:
                notes.append(
                    f"4D duration {m_tuned.job_duration_s:.4f} s not faster than flat throttled {m_throttled.job_duration_s:.4f} s"
                )
            if not stepper_ok:
                notes.append("4D open-loop stepper replay detected missed steps")
            if not throttled_ok:
                notes.append("4D flat throttled reference replay failed")
            extra_ok = vq_reduced_ok and faster_than_throttled_ok and stepper_ok and throttled_ok
            saved_vs_throttled = (
                (1.0 - m_tuned.job_duration_s / max(m_throttled.job_duration_s, 1e-6)) * 100.0
            )
            extra_checks = {
                "flat_high_vq_v": round(m_base.peak_vq_v, 3),
                "taper_4d_vq_v": round(m_tuned.peak_vq_v, 3),
                "vq_reduction_v": round(m_base.peak_vq_v - m_tuned.peak_vq_v, 3),
                "flat_throttled_duration_s": round(m_throttled.job_duration_s, 5),
                "flat_throttled_vq_v": round(m_throttled.peak_vq_v, 3),
                "time_saved_vs_throttled_pct": round(saved_vs_throttled, 2),
                "open_loop_stepper_passed": stepper_ok,
                "open_loop_stepper_missed_steps": bool(sim_stepper.missed_step_detected),
                "open_loop_stepper_peak_torque_util_pct": round(
                    float(sim_stepper.peak_torque_util_pct), 2
                ),
            }
        elif job.job_id == "shaped_corner_precision_pareto":
            # Track 5A Pareto assertions:
            # 1) FOC: lower stray_um and missed_um at comparable or better ringing tail
            # 2) Low-freq 2WD open-loop stepper: significant R=1.5 mm circle-shrinkage
            #    reduction with zero missed steps
            lowfreq_params = PlantParams(
                name="LowFreq-2WD-CoreXY-350",
                f_x_hz=48.0,
                zeta_x=0.055,
                m_x_kg=0.45,
                f_y_hz=38.0,
                zeta_y=0.050,
                m_y_kg=1.20,
                motors_per_belt=1,
                v_bus_usable_v=22.0,
            )
            lowfreq_stepper = StepperDriveParams(
                name="NEMA17-2WD-24V",
                holding_torque_nm=0.48,
                v_bus_v=24.0,
                i_rms_a=1.2,
                motors_per_belt=1,
            )
            wp_2wd_base = replay_klippy_batch_to_plant(
                root,
                cfg_5a_2wd_base,
                job.gcode_text,
                params=lowfreq_params,
                config=wp_cfg,
                plant_mode="foc",
            )
            wp_2wd_tuned = replay_klippy_batch_to_plant(
                root,
                cfg_5a_2wd_tuned,
                job.gcode_text,
                params=lowfreq_params,
                config=wp_cfg,
                plant_mode="foc",
            )
            m_2wd_base = _evaluate_wire_run(wp_2wd_base, job)
            m_2wd_tuned = _evaluate_wire_run(wp_2wd_tuned, job)

            sim_2wd_base = simulate_2d_trajectory_on_plant(
                lowfreq_params,
                m_2wd_base.t_s,
                m_2wd_base.x_cmd_mm,
                m_2wd_base.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=lowfreq_stepper,
                spatial_stiffness=True,
            )
            sim_2wd_tuned = simulate_2d_trajectory_on_plant(
                lowfreq_params,
                m_2wd_tuned.t_s,
                m_2wd_tuned.x_cmd_mm,
                m_2wd_tuned.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=lowfreq_stepper,
                spatial_stiffness=True,
            )

            foc_base_shrink_um = _measure_circle_shrinkage_um(m_base.x_act_mm, m_base.y_act_mm)
            foc_tuned_shrink_um = _measure_circle_shrinkage_um(m_tuned.x_act_mm, m_tuned.y_act_mm)
            twd_base_shrink_um = _measure_circle_shrinkage_um(
                sim_2wd_base.x_load_mm, sim_2wd_base.y_load_mm
            )
            twd_tuned_shrink_um = _measure_circle_shrinkage_um(
                sim_2wd_tuned.x_load_mm, sim_2wd_tuned.y_load_mm
            )
            twd_shrink_red_pct = (
                (1.0 - twd_tuned_shrink_um / max(twd_base_shrink_um, 1e-6)) * 100.0
                if twd_base_shrink_um > 1e-3
                else 0.0
            )

            foc_stray_ok = m_tuned.stray_um < m_base.stray_um
            foc_missed_ok = m_tuned.missed_um < m_base.missed_um
            foc_ring_ok = m_tuned.ringing_tail_um <= m_base.ringing_tail_um + 5.0
            twd_wire_ok = bool(
                m_2wd_base.step_timing_ok
                and m_2wd_base.corexy_sync_ok
                and m_2wd_tuned.step_timing_ok
                and m_2wd_tuned.corexy_sync_ok
            )
            twd_stepper_ok = not bool(sim_2wd_tuned.missed_step_detected)
            twd_shrink_ok = twd_tuned_shrink_um < twd_base_shrink_um and twd_shrink_red_pct >= 20.0

            if not foc_stray_ok:
                notes.append(
                    f"5A FOC stray {m_tuned.stray_um:.1f} um did not beat baseline {m_base.stray_um:.1f} um"
                )
            if not foc_missed_ok:
                notes.append(
                    f"5A FOC missed {m_tuned.missed_um:.1f} um did not beat baseline {m_base.missed_um:.1f} um"
                )
            if not foc_ring_ok:
                notes.append(
                    f"5A FOC ringing tail regressed: {m_base.ringing_tail_um:.1f} -> {m_tuned.ringing_tail_um:.1f} um"
                )
            if not twd_wire_ok:
                notes.append("5A low-freq 2WD wire step-timing/CoreXY sync check failed")
            if not twd_stepper_ok:
                notes.append("5A low-freq 2WD open-loop stepper detected missed steps")
            if not twd_shrink_ok:
                notes.append(
                    f"5A low-freq 2WD R=1.5mm circle shrinkage reduction {twd_shrink_red_pct:.1f}% "
                    f"({twd_base_shrink_um:.1f} -> {twd_tuned_shrink_um:.1f} um) < 20% target"
                )
            extra_ok = (
                foc_stray_ok
                and foc_missed_ok
                and foc_ring_ok
                and twd_wire_ok
                and twd_stepper_ok
                and twd_shrink_ok
            )
            extra_checks = {
                "foc_baseline_stray_um": round(m_base.stray_um, 3),
                "foc_tuned_stray_um": round(m_tuned.stray_um, 3),
                "foc_baseline_missed_um": round(m_base.missed_um, 3),
                "foc_tuned_missed_um": round(m_tuned.missed_um, 3),
                "foc_baseline_circle_shrinkage_um": round(foc_base_shrink_um, 2),
                "foc_tuned_circle_shrinkage_um": round(foc_tuned_shrink_um, 2),
                "lowfreq_2wd_baseline_circle_shrinkage_um": round(twd_base_shrink_um, 2),
                "lowfreq_2wd_tuned_circle_shrinkage_um": round(twd_tuned_shrink_um, 2),
                "lowfreq_2wd_circle_shrinkage_reduction_pct": round(twd_shrink_red_pct, 2),
                "lowfreq_2wd_stepper_passed": twd_stepper_ok,
                "lowfreq_2wd_stepper_missed_steps": bool(sim_2wd_tuned.missed_step_detected),
                "lowfreq_2wd_stepper_peak_torque_util_pct": round(
                    float(sim_2wd_tuned.peak_torque_util_pct), 2
                ),
            }
        elif job.job_id == "track5c_arc_pre_expand_holes":
            # Track 5C Pareto & physical safeguard assertions:
            # 1) AWD FOC WITH feedforward (host_table-class): net toolhead pre-expand cuts R=1.5mm
            #    radial error vs baseline and stays faster than Track 5A slowdown, while naive
            #    motor-only (include_belt=False) overshoots positive.
            # 2) Low-freq 2WD open-loop stepper (55.7/38.8 Hz): cuts R=1.5mm max radial error >= 25%
            #    and |mean_dr| >= 60%, beats naive motor-only overshoot, runs >= 1.3x faster than
            #    Track 5A slowdown, with zero missed steps.
            sim_foc_base = simulate_2d_trajectory_on_plant(
                params,
                m_base.t_s,
                m_base.x_cmd_mm,
                m_base.y_cmd_mm,
                drive_type="foc_closed_loop",
                spatial_stiffness=False,
            )
            sim_foc_tuned = simulate_2d_trajectory_on_plant(
                params,
                m_tuned.t_s,
                m_tuned.x_cmd_mm,
                m_tuned.y_cmd_mm,
                drive_type="foc_closed_loop",
                spatial_stiffness=False,
            )
            sim_foc_naive = simulate_2d_trajectory_on_plant(
                params,
                m_naive.t_s,
                m_naive.x_cmd_mm,
                m_naive.y_cmd_mm,
                drive_type="foc_closed_loop",
                spatial_stiffness=False,
            )
            foc_base_mean, foc_base_max = _measure_hole_radial_stats(
                sim_foc_base.x_load_mm, sim_foc_base.y_load_mm
            )
            foc_tuned_mean, foc_tuned_max = _measure_hole_radial_stats(
                sim_foc_tuned.x_load_mm, sim_foc_tuned.y_load_mm
            )
            foc_naive_mean, foc_naive_max = _measure_hole_radial_stats(
                sim_foc_naive.x_load_mm, sim_foc_naive.y_load_mm
            )
            foc_max_red_pct = (
                (1.0 - foc_tuned_max / max(foc_base_max, 1e-6)) * 100.0
                if foc_base_max > 1e-3
                else 0.0
            )
            foc_speedup_vs_5a = m_slow5a.job_duration_s / max(m_tuned.job_duration_s, 1e-6)

            twd_params = PlantParams(
                name="LowFreq-2WD-Voron-300",
                f_x_hz=55.7,
                zeta_x=0.055,
                m_x_kg=0.42,
                f_y_hz=38.8,
                zeta_y=0.050,
                m_y_kg=1.15,
                motors_per_belt=1,
                v_bus_usable_v=22.0,
            )
            twd_stepper = StepperDriveParams(
                name="NEMA17-2WD-24V",
                holding_torque_nm=0.48,
                v_bus_v=24.0,
                i_rms_a=1.2,
                motors_per_belt=1,
            )
            wp_2wd_base = replay_klippy_batch_to_plant(
                root, cfg_5c_2wd_base, job.gcode_text, params=twd_params, config=wp_cfg, plant_mode="foc"
            )
            wp_2wd_tuned = replay_klippy_batch_to_plant(
                root, cfg_5c_2wd_tuned, job.gcode_text, params=twd_params, config=wp_cfg, plant_mode="foc"
            )
            wp_2wd_naive = replay_klippy_batch_to_plant(
                root, cfg_5c_2wd_naive, job.gcode_text, params=twd_params, config=wp_cfg, plant_mode="foc"
            )
            wp_2wd_slow5a = replay_klippy_batch_to_plant(
                root, cfg_5c_2wd_slow5a, job.gcode_text, params=twd_params, config=wp_cfg, plant_mode="foc"
            )
            m_2wd_base = _evaluate_wire_run(wp_2wd_base, job)
            m_2wd_tuned = _evaluate_wire_run(wp_2wd_tuned, job)
            m_2wd_naive = _evaluate_wire_run(wp_2wd_naive, job)
            m_2wd_slow5a = _evaluate_wire_run(wp_2wd_slow5a, job)

            sim_2wd_base = simulate_2d_trajectory_on_plant(
                twd_params,
                m_2wd_base.t_s,
                m_2wd_base.x_cmd_mm,
                m_2wd_base.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=twd_stepper,
                spatial_stiffness=False,
            )
            sim_2wd_tuned = simulate_2d_trajectory_on_plant(
                twd_params,
                m_2wd_tuned.t_s,
                m_2wd_tuned.x_cmd_mm,
                m_2wd_tuned.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=twd_stepper,
                spatial_stiffness=False,
            )
            sim_2wd_naive = simulate_2d_trajectory_on_plant(
                twd_params,
                m_2wd_naive.t_s,
                m_2wd_naive.x_cmd_mm,
                m_2wd_naive.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=twd_stepper,
                spatial_stiffness=False,
            )
            twd_base_mean, twd_base_max = _measure_hole_radial_stats(
                sim_2wd_base.x_load_mm, sim_2wd_base.y_load_mm
            )
            twd_tuned_mean, twd_tuned_max = _measure_hole_radial_stats(
                sim_2wd_tuned.x_load_mm, sim_2wd_tuned.y_load_mm
            )
            twd_naive_mean, twd_naive_max = _measure_hole_radial_stats(
                sim_2wd_naive.x_load_mm, sim_2wd_naive.y_load_mm
            )
            twd_max_red_pct = (
                (1.0 - twd_tuned_max / max(twd_base_max, 1e-6)) * 100.0
                if twd_base_max > 1e-3
                else 0.0
            )
            twd_mean_red_pct = (
                (1.0 - abs(twd_tuned_mean) / max(abs(twd_base_mean), 1e-6)) * 100.0
                if abs(twd_base_mean) > 1e-3
                else 0.0
            )
            twd_speedup_vs_5a = m_2wd_slow5a.job_duration_s / max(m_2wd_tuned.job_duration_s, 1e-6)

            foc_err_ok = foc_tuned_max < foc_base_max and abs(foc_tuned_mean) < abs(foc_base_mean)
            foc_naive_overshot_ok = foc_naive_mean > 0.0
            foc_speed_ok = foc_speedup_vs_5a >= 1.10
            twd_wire_ok = bool(
                m_2wd_base.step_timing_ok
                and m_2wd_base.corexy_sync_ok
                and m_2wd_tuned.step_timing_ok
                and m_2wd_tuned.corexy_sync_ok
            )
            twd_stepper_ok = not bool(sim_2wd_tuned.missed_step_detected)
            twd_err_ok = (
                twd_max_red_pct >= 25.0
                and twd_mean_red_pct >= 60.0
                and twd_tuned_max < twd_naive_max
                and twd_naive_mean > 0.0
            )
            twd_speed_ok = twd_speedup_vs_5a >= 1.30

            if not foc_err_ok:
                notes.append(
                    f"5C FOC R=1.5mm error did not improve: base {foc_base_mean:+.1f}/{foc_base_max:.1f} -> "
                    f"tuned {foc_tuned_mean:+.1f}/{foc_tuned_max:.1f} um"
                )
            if not foc_naive_overshot_ok:
                notes.append(f"5C FOC naive motor-only did not overshoot positive ({foc_naive_mean:+.1f} um)")
            if not foc_speed_ok:
                notes.append(f"5C FOC speedup vs 5A slowdown {foc_speedup_vs_5a:.2f}x < 1.10x")
            if not twd_wire_ok:
                notes.append("5C 2WD wire step-timing/CoreXY sync failed")
            if not twd_stepper_ok:
                notes.append("5C 2WD open-loop stepper detected missed steps")
            if not twd_err_ok:
                notes.append(
                    f"5C 2WD R=1.5mm reduction {twd_max_red_pct:.1f}% max / {twd_mean_red_pct:.1f}% mean "
                    f"(naive={twd_naive_mean:+.1f}/{twd_naive_max:.1f} um) failed gate"
                )
            if not twd_speed_ok:
                notes.append(f"5C 2WD speedup vs 5A slowdown {twd_speedup_vs_5a:.2f}x < 1.30x")

            extra_ok = (
                foc_err_ok
                and foc_naive_overshot_ok
                and foc_speed_ok
                and twd_wire_ok
                and twd_stepper_ok
                and twd_err_ok
                and twd_speed_ok
            )
            extra_checks = {
                "foc_ff_required_for_pre_expand": True,
                "foc_base_mean_dr_um": round(foc_base_mean, 2),
                "foc_base_max_dr_um": round(foc_base_max, 2),
                "foc_tuned_mean_dr_um": round(foc_tuned_mean, 2),
                "foc_tuned_max_dr_um": round(foc_tuned_max, 2),
                "foc_naive_mean_dr_um": round(foc_naive_mean, 2),
                "foc_naive_max_dr_um": round(foc_naive_max, 2),
                "foc_max_dr_reduction_pct": round(foc_max_red_pct, 2),
                "foc_speedup_vs_5a_slowdown": round(foc_speedup_vs_5a, 2),
                "twd_base_mean_dr_um": round(twd_base_mean, 2),
                "twd_base_max_dr_um": round(twd_base_max, 2),
                "twd_tuned_mean_dr_um": round(twd_tuned_mean, 2),
                "twd_tuned_max_dr_um": round(twd_tuned_max, 2),
                "twd_naive_mean_dr_um": round(twd_naive_mean, 2),
                "twd_naive_max_dr_um": round(twd_naive_max, 2),
                "twd_max_dr_reduction_pct": round(twd_max_red_pct, 2),
                "twd_mean_dr_reduction_pct": round(twd_mean_red_pct, 2),
                "twd_speedup_vs_5a_slowdown": round(twd_speedup_vs_5a, 2),
                "twd_stepper_passed": twd_stepper_ok,
                "twd_stepper_missed_steps": bool(sim_2wd_tuned.missed_step_detected),
            }
        elif job.job_id == "scurve_c2_corner_spline_pareto":
            # C^2 Corner-Spline & Global C^2 S-Curve Pareto assertions:
            # 1) Feedforwarded FOC plant (smooth_flatness's intended closed-loop regime):
            #    C^2 spline beats stock trapezoidal on BOTH duration and worst contour error,
            #    and Global C^2 beats stock on worst contour error & frame rocking.
            # 2) Direct wire-to-plant audit: lower corner rounding (missed_um), lower 65 Hz
            #    frame rocking, lower peak PA extruder accel, exact E conservation (<= 0.02 mm).
            # 3) Low-freq 2WD open-loop stepper completes with zero missed steps.
            sim_ff_base = simulate_2d_trajectory_on_plant(
                c2_params, m_base.t_s, m_base.x_cmd_mm, m_base.y_cmd_mm,
                drive_type="foc_closed_loop", spatial_stiffness=False,
            )
            sim_ff_spline = simulate_2d_trajectory_on_plant(
                c2_params, m_tuned.t_s, m_tuned.x_cmd_mm, m_tuned.y_cmd_mm,
                drive_type="foc_closed_loop", spatial_stiffness=False,
            )
            sim_ff_global = simulate_2d_trajectory_on_plant(
                c2_params, m_global_c2.t_s, m_global_c2.x_cmd_mm, m_global_c2.y_cmd_mm,
                drive_type="foc_closed_loop", spatial_stiffness=False,
            )
            aud_ff_base = audit_corner_deviation(
                sim_ff_base.x_load_mm, sim_ff_base.y_load_mm, job.reference_xy_mm
            )
            aud_ff_spline = audit_corner_deviation(
                sim_ff_spline.x_load_mm, sim_ff_spline.y_load_mm, job.reference_xy_mm
            )
            aud_ff_global = audit_corner_deviation(
                sim_ff_global.x_load_mm, sim_ff_global.y_load_mm, job.reference_xy_mm
            )

            twd_c2_params = PlantParams(
                name="Voron-2WD-60Hz-Stepper",
                f_x_hz=60.0,
                zeta_x=0.055,
                m_x_kg=0.45,
                f_y_hz=45.0,
                zeta_y=0.050,
                m_y_kg=1.15,
                motors_per_belt=1,
                v_bus_usable_v=22.0,
            )
            twd_c2_stepper = StepperDriveParams(
                name="NEMA17-2WD-24V",
                holding_torque_nm=0.48,
                v_bus_v=24.0,
                i_rms_a=1.2,
                motors_per_belt=1,
            )
            wp_c2_2wd = replay_klippy_batch_to_plant(
                root,
                cfg_c2_2wd_spline,
                job.gcode_text,
                params=twd_c2_params,
                config=wp_cfg,
                plant_mode="foc",
            )
            m_c2_2wd = _evaluate_wire_run(wp_c2_2wd, job)
            sim_c2_2wd = simulate_2d_trajectory_on_plant(
                twd_c2_params,
                m_c2_2wd.t_s,
                m_c2_2wd.x_cmd_mm,
                m_c2_2wd.y_cmd_mm,
                drive_type="open_loop_stepper",
                stepper=twd_c2_stepper,
                spatial_stiffness=True,
            )

            spline_faster_ok = m_tuned.job_duration_s < m_base.job_duration_s
            spline_err_ok = (
                aud_ff_spline.worst_geom_err_um < aud_ff_base.worst_geom_err_um
                and m_tuned.missed_um < m_base.missed_um
            )
            global_c2_ok = (
                m_global_c2.passed
                and aud_ff_global.worst_geom_err_um < aud_ff_base.worst_geom_err_um
                and m_global_c2.missed_steps == 0
            )
            frame_ok = (
                m_tuned.peak_frame_mode_um < m_base.peak_frame_mode_um
                and m_global_c2.peak_frame_mode_um < m_base.peak_frame_mode_um
            )
            pa_bead_ok = (
                m_global_c2.viscoelastic_bead_rms_pct < m_base.viscoelastic_bead_rms_pct
                and m_tuned.follower_pa.bead_width_err_pct <= m_base.follower_pa.bead_width_err_pct + 0.5
                and m_tuned.follower_pa.peak_e_accel_mm_s2 < m_base.follower_pa.peak_e_accel_mm_s2
            )
            e_delta_spline = abs(m_tuned.e_final_mm - m_base.e_final_mm)
            e_delta_global = abs(m_global_c2.e_final_mm - m_base.e_final_mm)
            e_conserved_ok = e_delta_spline <= 0.02 and e_delta_global <= 0.02
            twd_stepper_ok = bool(
                m_c2_2wd.step_timing_ok
                and m_c2_2wd.corexy_sync_ok
                and not sim_c2_2wd.missed_step_detected
            )

            if not spline_faster_ok:
                notes.append(
                    f"C^2 spline duration {m_tuned.job_duration_s:.4f}s did not beat baseline {m_base.job_duration_s:.4f}s"
                )
            if not spline_err_ok:
                notes.append(
                    f"C^2 spline FF-FOC err {aud_ff_spline.worst_geom_err_um:.1f} um / missed {m_tuned.missed_um:.1f} um "
                    f"did not beat baseline {aud_ff_base.worst_geom_err_um:.1f} / {m_base.missed_um:.1f} um"
                )
            if not global_c2_ok:
                notes.append(
                    f"Global C^2 FF-FOC err {aud_ff_global.worst_geom_err_um:.1f} um failed vs baseline {aud_ff_base.worst_geom_err_um:.1f} um"
                )
            if not frame_ok:
                notes.append(
                    f"Frame rocking did not improve: base={m_base.peak_frame_mode_um:.1f} "
                    f"spline={m_tuned.peak_frame_mode_um:.1f} global={m_global_c2.peak_frame_mode_um:.1f} um"
                )
            if not pa_bead_ok:
                notes.append(
                    f"PA/viscoelastic audit regressed: bead base={m_base.viscoelastic_bead_rms_pct:.1f}% "
                    f"spline={m_tuned.viscoelastic_bead_rms_pct:.1f}% global={m_global_c2.viscoelastic_bead_rms_pct:.1f}% "
                    f"e_acc base={m_base.follower_pa.peak_e_accel_mm_s2:.0f} spline={m_tuned.follower_pa.peak_e_accel_mm_s2:.0f}"
                )
            if not e_conserved_ok:
                notes.append(
                    f"Extruder E conservation delta exceeded 0.02 mm: spline={e_delta_spline:.4f}, global={e_delta_global:.4f}"
                )
            if not twd_stepper_ok:
                notes.append("C^2 spline low-freq 2WD open-loop stepper failed or missed steps")

            extra_ok = (
                spline_faster_ok
                and spline_err_ok
                and global_c2_ok
                and frame_ok
                and pa_bead_ok
                and e_conserved_ok
                and twd_stepper_ok
            )
            extra_checks = {
                "ff_foc_base_worst_err_um": round(aud_ff_base.worst_geom_err_um, 2),
                "ff_foc_spline_worst_err_um": round(aud_ff_spline.worst_geom_err_um, 2),
                "ff_foc_global_c2_worst_err_um": round(aud_ff_global.worst_geom_err_um, 2),
                "base_frame_mode_um": round(m_base.peak_frame_mode_um, 2),
                "spline_frame_mode_um": round(m_tuned.peak_frame_mode_um, 2),
                "global_c2_frame_mode_um": round(m_global_c2.peak_frame_mode_um, 2),
                "base_bead_rms_pct": round(m_base.viscoelastic_bead_rms_pct, 2),
                "spline_bead_rms_pct": round(m_tuned.viscoelastic_bead_rms_pct, 2),
                "global_c2_bead_rms_pct": round(m_global_c2.viscoelastic_bead_rms_pct, 2),
                "global_c2_duration_s": round(m_global_c2.job_duration_s, 5),
                "e_delta_spline_mm": round(e_delta_spline, 5),
                "e_delta_global_c2_mm": round(e_delta_global, 5),
                "twd_stepper_passed": twd_stepper_ok,
                "twd_stepper_missed_steps": bool(sim_c2_2wd.missed_step_detected),
            }
        elif job.job_id == "state_shape_full_stack_pareto":
            # Full State+Shape stack on spatially-varying 3D FEA + CoreXY cross-coupling plant:
            # 1) Spatial FEA stiffness modulation was active on the wire-to-plant replay
            # 2) On feedforwarded FOC (smooth_flatness's intended closed-loop regime) with
            #    spatial belt stiffness, the State+Shape stack beats stock smooth_mzv worst
            #    geometric contour error at the off-center bed corner
            # 3) Exact E conservation (<= 0.02 mm) and zero missed steps
            sim_ss_base = simulate_2d_trajectory_on_plant(
                ss_params,
                m_base.t_s,
                m_base.x_cmd_mm,
                m_base.y_cmd_mm,
                drive_type="foc_closed_loop",
                spatial_stiffness=True,
            )
            sim_ss_tuned = simulate_2d_trajectory_on_plant(
                ss_params,
                m_tuned.t_s,
                m_tuned.x_cmd_mm,
                m_tuned.y_cmd_mm,
                drive_type="foc_closed_loop",
                spatial_stiffness=True,
            )
            aud_ss_base = audit_corner_deviation(
                sim_ss_base.x_load_mm, sim_ss_base.y_load_mm, job.reference_xy_mm
            )
            aud_ss_tuned = audit_corner_deviation(
                sim_ss_tuned.x_load_mm, sim_ss_tuned.y_load_mm, job.reference_xy_mm
            )
            err_improved_ok = aud_ss_tuned.worst_geom_err_um < aud_ss_base.worst_geom_err_um
            e_delta_ss = abs(m_tuned.e_final_mm - m_base.e_final_mm)
            e_ok = e_delta_ss <= 0.02
            if not ss_spatial_active:
                notes.append("Spatial 3D FEA stiffness was not active during State+Shape replay")
            if not err_improved_ok:
                notes.append(
                    f"State+Shape FF-FOC error {aud_ss_tuned.worst_geom_err_um:.1f} um did not beat stock {aud_ss_base.worst_geom_err_um:.1f} um"
                )
            if not e_ok:
                notes.append(f"State+Shape E conservation delta {e_delta_ss:.4f} mm > 0.02 mm")
            extra_ok = ss_spatial_active and err_improved_ok and e_ok
            extra_checks = {
                "spatial_fea_stiffness_active": ss_spatial_active,
                "ff_foc_base_worst_err_um": round(aud_ss_base.worst_geom_err_um, 2),
                "ff_foc_tuned_worst_err_um": round(aud_ss_tuned.worst_geom_err_um, 2),
                "ff_foc_geom_err_reduction_pct": round(
                    (1.0 - aud_ss_tuned.worst_geom_err_um / max(aud_ss_base.worst_geom_err_um, 1e-6)) * 100.0, 2
                ),
                "e_delta_mm": round(e_delta_ss, 5),
                "tuned_frame_mode_um": round(m_tuned.peak_frame_mode_um, 2),
                "base_bead_rms_pct": round(m_base.viscoelastic_bead_rms_pct, 2),
                "tuned_bead_rms_pct": round(m_tuned.viscoelastic_bead_rms_pct, 2),
            }

        job_ok = (
            m_base.passed
            and m_tuned.passed
            and flow_ok
            and extra_ok
            and math.isfinite(m_tuned.worst_geom_err_um)
        )
        job_results.append(
            JobABComparison(
                job_id=job.job_id,
                title=job.title,
                focus_area=job.focus_area,
                passed=job_ok,
                time_saved_pct=t_saved,
                speedup_x=speedup,
                geom_err_delta_um=geom_delta,
                ringing_delta_um=ring_delta,
                flow_cap_respected=flow_ok,
                baseline=m_base,
                tuned=m_tuned,
                notes=notes,
                extra_checks=extra_checks,
            )
        )

    belt_stress: list[BeltDiagonalStressCase] = []
    if include_belt_stress and mixed_pair is not None:
        belt_stress = run_box_diagonal_belt_stress(spec, mixed_pair[0], mixed_pair[1])

    fleet_stress: list[FleetPrinterStressResult] = []
    if include_fleet_stress:
        fleet_stress = run_planner_fleet_stress(root)

    mpc_la: MpcLookaheadABResult | None = None
    if include_mpc_lookahead:
        mpc_la = run_mpc_lookahead_ab_bench(root)

    tot_base = sum(j.baseline.job_duration_s for j in job_results)
    tot_tuned = sum(j.tuned.job_duration_s for j in job_results)
    agg_saved = (1.0 - tot_tuned / max(tot_base, 1e-6)) * 100.0
    agg_speedup = tot_base / max(tot_tuned, 1e-6)

    overall_ok = (
        all(j.passed for j in job_results)
        and all(b.passed for b in belt_stress)
        and all(f.passed for f in fleet_stress)
        and (mpc_la is None or mpc_la.passed)
    )
    report = PlannerABBenchReport(
        printer_name=params.name,
        kalico_repo=str(root),
        passed=overall_ok,
        jobs=job_results,
        belt_stress=belt_stress,
        fleet_stress=fleet_stress,
        mpc_lookahead=mpc_la,
        total_baseline_s=tot_base,
        total_tuned_s=tot_tuned,
        aggregate_time_saved_pct=agg_saved,
        aggregate_speedup_x=agg_speedup,
        corpus_dt_s=dt_plant_s,
    )
    if report_html_path is not None:
        write_planner_ab_html(report, report_html_path)
    return report


def _svg_polyline_xy(
    x_b: np.ndarray,
    y_b: np.ndarray,
    x_t: np.ndarray,
    y_t: np.ndarray,
    *,
    width: int = 420,
    height: int = 240,
) -> str:
    all_x = np.concatenate([x_b, x_t])
    all_y = np.concatenate([y_b, y_t])
    xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
    ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
    span = max(xmax - xmin, ymax - ymin, 1.0)
    pad = 18.0
    scale = min((width - 2 * pad) / span, (height - 2 * pad) / span)

    def _pts(xa: np.ndarray, ya: np.ndarray) -> str:
        stride = max(1, len(xa) // 500)
        xs = xa[::stride]
        ys = ya[::stride]
        return " ".join(
            f"{pad + (px - xmin) * scale:.1f},{height - pad - (py - ymin) * scale:.1f}"
            for px, py in zip(xs, ys)
        )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'style="background:#0f172a;border:1px solid #334155;border-radius:8px">'
        f'<polyline fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4,3" '
        f'points="{_pts(x_b, y_b)}" />'
        f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" '
        f'points="{_pts(x_t, y_t)}" />'
        f"</svg>"
    )


def write_planner_ab_html(
    report: PlannerABBenchReport,
    out_path: str | pathlib.Path,
) -> pathlib.Path:
    """Write a self-contained dark-themed HTML/SVG Pareto diff report."""
    dest = pathlib.Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    badge = (
        '<span style="color:#4ade80;font-weight:700">PASS</span>'
        if report.passed
        else '<span style="color:#f87171;font-weight:700">FAIL</span>'
    )
    job_rows = []
    svg_cards = []
    for j in report.jobs:
        st = "PASS" if j.passed else "FAIL"
        col = "#4ade80" if j.passed else "#f87171"
        job_rows.append(
            f"<tr><td>{html.escape(j.title)}</td>"
            f"<td style='color:{col};font-weight:700'>{st}</td>"
            f"<td>{j.baseline.job_duration_s:.3f}s → {j.tuned.job_duration_s:.3f}s "
            f"(<b>{j.time_saved_pct:+.1f}%</b>)</td>"
            f"<td>{j.baseline.worst_geom_err_um:.1f} → {j.tuned.worst_geom_err_um:.1f} µm</td>"
            f"<td>{j.baseline.ringing_tail_um:.1f} → {j.tuned.ringing_tail_um:.1f} µm</td>"
            f"<td>{j.tuned.peak_flow_mm3_s:.1f} mm³/s</td>"
            f"<td>{j.tuned.xy_e_phase_lag_ms:.1f} ms</td>"
            f"<td>{j.tuned.peak_iq_a:.2f} A / {j.tuned.peak_vq_v:.1f} V</td></tr>"
        )
        svg = _svg_polyline_xy(
            j.baseline.x_act_mm, j.baseline.y_act_mm, j.tuned.x_act_mm, j.tuned.y_act_mm
        )
        svg_cards.append(
            f"<div style='background:#1e293b;padding:12px;border-radius:10px'>"
            f"<div style='font-size:13px;font-weight:600;margin-bottom:6px'>{html.escape(j.title)}</div>"
            f"{svg}</div>"
        )

    ws4_items: list[str] = []
    for j in report.jobs:
        ec = j.extra_checks
        if j.job_id == "blended_retract_ramp_seams" and ec:
            sp_badge = "PASS" if ec.get("spiral_passed") else "FAIL"
            sp_col = "#4ade80" if ec.get("spiral_passed") else "#f87171"
            ws4_items.append(
                f"<tr><td><b>Workstream 4B</b> (Blended Retract + Ramp/Spiral Z-Hop)</td>"
                f"<td>Linear → Ramp: <b>{j.baseline.job_duration_s:.3f}s → {j.tuned.job_duration_s:.3f}s</b> "
                f"(<b>{j.time_saved_pct:+.1f}%</b>) | Contour Δ: {ec.get('contour_delta_um', 0.0):+.1f} µm | "
                f"Strict 0.4 mm nozzle cap: ON | Bed-bounds Spiral Z-Hop: "
                f"<span style='color:{sp_col};font-weight:700'>{sp_badge}</span> "
                f"({ec.get('spiral_duration_s', 0.0):.3f}s, {ec.get('spiral_missed_steps', 0)} missed)</td></tr>"
            )
        elif j.job_id == "high_speed_taper_asymmetric_brake" and ec:
            st_badge = "PASS" if ec.get("open_loop_stepper_passed") else "FAIL"
            st_col = "#4ade80" if ec.get("open_loop_stepper_passed") else "#f87171"
            ws4_items.append(
                f"<tr><td><b>Workstream 4D</b> (950 mm/s Taper + Asymmetric Braking)</td>"
                f"<td>Peak Vq: <b>{ec.get('flat_high_vq_v', 0.0):.2f} V → {ec.get('taper_4d_vq_v', 0.0):.2f} V</b> "
                f"({-float(ec.get('vq_reduction_v', 0.0)):+.2f} V) | Duration: "
                f"<b>{j.tuned.job_duration_s:.4f}s</b> vs Flat High {j.baseline.job_duration_s:.4f}s &amp; "
                f"Flat Throttled {ec.get('flat_throttled_duration_s', 0.0):.4f}s "
                f"(<b>{ec.get('time_saved_vs_throttled_pct', 0.0):+.1f}%</b> faster) | Open-Loop Stepper: "
                f"<span style='color:{st_col};font-weight:700'>{st_badge}</span> "
                f"({ec.get('open_loop_stepper_peak_torque_util_pct', 0.0):.1f}% peak torque, "
                f"missed={ec.get('open_loop_stepper_missed_steps', False)})</td></tr>"
            )
        elif j.job_id == "shaped_corner_precision_pareto" and ec:
            st_badge = "PASS" if ec.get("lowfreq_2wd_stepper_passed") else "FAIL"
            st_col = "#4ade80" if ec.get("lowfreq_2wd_stepper_passed") else "#f87171"
            ws4_items.append(
                f"<tr><td><b>Track 5A</b> (Post-Shaper Corner Deviation <code>shaped_corner</code>)</td>"
                f"<td>FOC Stray: <b>{ec.get('foc_baseline_stray_um', 0.0):.1f} → "
                f"{ec.get('foc_tuned_stray_um', 0.0):.1f} µm</b> | FOC Missed: "
                f"<b>{ec.get('foc_baseline_missed_um', 0.0):.1f} → "
                f"{ec.get('foc_tuned_missed_um', 0.0):.1f} µm</b> | "
                f"Low-Freq 2WD R=1.5mm Circle Shrinkage: "
                f"<b>{ec.get('lowfreq_2wd_baseline_circle_shrinkage_um', 0.0):.1f} → "
                f"{ec.get('lowfreq_2wd_tuned_circle_shrinkage_um', 0.0):.1f} µm</b> "
                f"(<b>-{ec.get('lowfreq_2wd_circle_shrinkage_reduction_pct', 0.0):.1f}%</b>) | "
                f"2WD Stepper: <span style='color:{st_col};font-weight:700'>{st_badge}</span> "
                f"({ec.get('lowfreq_2wd_stepper_peak_torque_util_pct', 0.0):.1f}% peak torque, "
                f"missed={ec.get('lowfreq_2wd_stepper_missed_steps', False)})</td></tr>"
            )
        elif j.job_id == "track5c_arc_pre_expand_holes" and ec:
            st_badge = "PASS" if ec.get("twd_stepper_passed") else "FAIL"
            st_col = "#4ade80" if ec.get("twd_stepper_passed") else "#f87171"
            ws4_items.append(
                f"<tr><td><b>Track 5C</b> (Post-Shaper G2/G3 Arc Pre-Expansion <code>shaper_pre_expand</code>)</td>"
                f"<td>FOC+FF R=1.5mm: <b>{ec.get('foc_base_mean_dr_um', 0.0):+.1f}/{ec.get('foc_base_max_dr_um', 0.0):.1f} → "
                f"{ec.get('foc_tuned_mean_dr_um', 0.0):+.1f}/{ec.get('foc_tuned_max_dr_um', 0.0):.1f} µm</b> "
                f"(<b>-{ec.get('foc_max_dr_reduction_pct', 0.0):.1f}%</b>, "
                f"<b>{ec.get('foc_speedup_vs_5a_slowdown', 1.0):.2f}×</b> vs 5A slowdown; "
                f"naive={ec.get('foc_naive_mean_dr_um', 0.0):+.1f} µm) | "
                f"2WD Stepper R=1.5mm: <b>{ec.get('twd_base_mean_dr_um', 0.0):+.1f}/{ec.get('twd_base_max_dr_um', 0.0):.1f} → "
                f"{ec.get('twd_tuned_mean_dr_um', 0.0):+.1f}/{ec.get('twd_tuned_max_dr_um', 0.0):.1f} µm</b> "
                f"(<b>-{ec.get('twd_max_dr_reduction_pct', 0.0):.1f}%</b> max / "
                f"<b>-{ec.get('twd_mean_dr_reduction_pct', 0.0):.1f}%</b> mean, "
                f"<b>{ec.get('twd_speedup_vs_5a_slowdown', 1.0):.2f}×</b> vs 5A slowdown; "
                f"naive={ec.get('twd_naive_mean_dr_um', 0.0):+.1f}/{ec.get('twd_naive_max_dr_um', 0.0):.1f} µm) | "
                f"2WD Stepper: <span style='color:{st_col};font-weight:700'>{st_badge}</span></td></tr>"
            )
    ws4_html = (
        "<h2>Workstream 4B, 4D &amp; Track 5A/5C Pareto Verification</h2>"
        "<table><tr><th>Workstream / Track</th><th>Pareto &amp; Safety Audit</th></tr>"
        + "".join(ws4_items)
        + "</table>"
        if ws4_items
        else ""
    )

    belt_rows = "".join(
        f"<tr><td>{html.escape(b.label)}</td><td>{b.envelope}</td><td>{b.bed_region}</td>"
        f"<td>{b.min_span_tension_n:.1f} N</td><td>{b.any_slack}</td>"
        f"<td>{b.any_tooth_jump}</td><td>{b.peak_yaw_error_um:.1f} µm</td>"
        f"<td>{b.peak_nozzle_error_with_yaw_um:.1f} µm</td>"
        f"<td>{b.peak_iq_a:.2f} A / {b.peak_vq_v:.1f} V</td></tr>"
        for b in report.belt_stress
    )

    fleet_rows = "".join(
        f"<tr><td>{html.escape(f.printer_name)}</td><td>{f.drive_type}</td>"
        f"<td>{f.time_saved_pct:+.1f}%</td>"
        f"<td>{f.baseline_worst_err_um:.1f} → {f.tuned_worst_err_um:.1f} µm</td>"
        f"<td>{f.tuned_mistuned_worst_err_um:.1f} µm</td>"
        f"<td>{f.tuned_peak_torque_util_pct:.1f}%</td>"
        f"<td>{f.missed_steps_detected}</td></tr>"
        for f in report.fleet_stress
    )

    mpc_html = ""
    if report.mpc_lookahead is not None:
        m = report.mpc_lookahead
        mpc_html = (
            f"<h2>Lagged-Hotend ControlMPC Lookahead A/B (heater_lag={m.heater_lag_s:.2f}s, "
            f"lookahead={m.lookahead_time_s:.2f}s)</h2>"
            f"<p>Peak Droop: <b>{m.baseline_droop_c:.3f} → {m.lookahead_droop_c:.3f} °C</b> "
            f"({m.droop_reduction_pct:+.1f}%) | Peak Overshoot: "
            f"<b>{m.baseline_overshoot_c:.3f} → {m.lookahead_overshoot_c:.3f} °C</b> "
            f"({m.overshoot_reduction_pct:+.1f}%) | Viscosity Surge: "
            f"{m.baseline_viscosity_surge_pct:.1f}% → {m.lookahead_viscosity_surge_pct:.1f}% | "
            f"Steady-State Bias: {m.lookahead_steady_state_bias_c:+.4f} °C</p>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>PrintSim Kalico Planner A/B SIL Report</title>
<style>
body{{background:#0b1120;color:#e2e8f0;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;margin:24px}}
table{{width:100%;border-collapse:collapse;margin:14px 0;font-size:13px}}
th,td{{border:1px solid #334155;padding:8px 10px;text-align:left}}
th{{background:#1e293b;color:#93c5fd}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:14px;margin:16px 0}}
</style></head><body>
<h1>Kalico Motion-Planner A/B SIL Bench — {html.escape(report.printer_name)} ({badge})</h1>
<p>Aggregate Print Time: <b>{report.total_baseline_s:.3f}s → {report.total_tuned_s:.3f}s</b>
(<b>{report.aggregate_time_saved_pct:+.1f}%</b> saved, {report.aggregate_speedup_x:.2f}× speedup).
Dashed gray = Stock Baseline; Solid cyan = Tuned Stack.</p>
<h2>1. Real klippy.py Wire-to-Plant Torture Corpus</h2>
<p>Motor integration interval {report.corpus_dt_s * 1e6:g} µs.
Compare precision results at the same interval. Coarse sampling can reverse sub-micron rankings.</p>
<table><tr><th>Job</th><th>Status</th><th>Duration</th><th>Worst Geom Err</th>
<th>Ringing Tail</th><th>Peak Flow</th><th>XY-E Lag</th><th>Peak FOC</th></tr>
{"".join(job_rows)}</table>
<div class="grid">{"".join(svg_cards)}</div>
{ws4_html}
<h2>2. Nonlinear Per-Span Belt + Yaw-Racking Diagonal Stress</h2>
<table><tr><th>Case</th><th>Envelope</th><th>Region</th><th>Min T</th><th>Slack</th>
<th>Tooth Jump</th><th>Peak Yaw Err</th><th>Nozzle+Yaw Err</th><th>Peak FOC</th></tr>
{belt_rows}</table>
{"<h2>3. 4-Printer CoreXY Fleet Stress (Open-Loop Stepper &amp; FOC, ±5% Mistuning)</h2><table><tr><th>Printer</th><th>Drive</th><th>Time Saved</th><th>Contour Err</th><th>±5% Mistuned</th><th>Torque Util</th><th>Missed Steps</th></tr>" + fleet_rows + "</table>" if fleet_rows else ""}
{mpc_html}
</body></html>"""
    dest.write_text(doc, encoding="utf-8")
    return dest

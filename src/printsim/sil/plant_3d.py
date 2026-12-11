"""Full 3D & Multi-Architecture Software-in-the-Loop (SIL) Physical Plant.

Generalizes PrintSim's SIL platform beyond 2D CoreXY to full 3D, multi-Z,
multi-architecture, and multi-toolhead/MMU/INDX virtual bench evaluation:

1. **3D & Multi-Z Mechanics**:
   - 4-Z flying gantry Quad Gantry Leveling (Voron 2.4 QGL bilinear saddle solver)
   - 3-Z bed tilt adjustment (Voron Trident / RatRig V-Core least-squares plane)
   - Bed-mesh Z-compensation tracking (hydrated from 2D MITC4 ``solve_bed_plate_fem``)
     with Klipper-style fade-out and probe-deflection / Z-backlash residual tracking
   - Z-leadscrew periodic wobble (lateral XY + axial Z) and axial reversal backlash
   - Z-height modal frequency evolution across multi-layer prints (flying-gantry
     frame softening, bedslinger tall-part / Z-column cantilevering)

2. **Multi-Architecture Kinematics & Coupled Dynamics**:
   - ``corexy`` (2WD / AWD coupled A=x+y, B=x-y belts + spatial stiffness)
   - ``box_cartesian`` (decoupled X/Y + moving Z bed)
   - ``cartesian_bedslinger`` (decoupled X gantry + moving Y bed with live
     printed part-mass accumulation shifting ``m_y(t)`` and ``f_y(t)``)
   - ``delta`` (3-tower inverse/forward kinematics & 3x3 Jacobian from
     ``printsim.kinematics.solvers``, arm-reach & per-tower velocity/accel checks,
     Jacobian-projected effector compliance)
   - ``corexz`` (coupled A=x+z, B=x-z belts with gantry gravity torque bias +
     independent bedslinger Y axis)
   - ``idex`` (dual independent X carriages T0/T1 with primary, copy/duplicate,
     and mirror modes, collision-clearance checking, and combined Y inertia)
   - ``toolchanger`` (multi-head switching with dynamic per-toolhead mass &
     kinematic dock repeatability)

3. **Toolchanger / MMU / INDX State Machine**:
   - Deterministic finite-state lifecycle covering dock/pick, filament unload/load,
     inductive/cartridge reheat, purge-volume waste, Hagen-Poiseuille standby
     retraction ooze, filament runout recovery, and filament tangle stall handling.

Strict SI units (m, kg, s, N, rad, rad/s, N*m, Hz) are used internally in all
solvers; public configuration and result dataclasses carry explicit unit suffixes
(``_mm``, ``_um``, ``_g``, ``_kg``, ``_s``, ``_ms``, ``_hz``, ``_mm_s``, ``_mm_s2``,
``_mm3``, ``_n``, ``_nm``, ``_mrad``, ``_pct``, ``_c``, ``_n_per_m``).

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from printsim.fea.bed_plate_fem import BedPlateFEAResult, solve_bed_plate_fem
from printsim.kinematics.solvers import (
    _delta_jacobian,
    _delta_towers_xy,
    forward_kinematics,
    inverse_kinematics,
)
from printsim.schema import PrinterSpec, resolve_z_drive_mechanism

from .plant import PlantParams
from .stepper_plant import StepperDriveParams
from .trajectory_io import PlannerTrajectory

__all__ = [
    "Architecture3D",
    "ZArchitecture3D",
    "IdexMode",
    "MultiToolSystemType",
    "ZDriveConfig3D",
    "BedMeshSurface3D",
    "MultiZLevelingIteration",
    "MultiZLevelingResult",
    "run_quad_gantry_level",
    "run_z_tilt_adjust",
    "ToolSpec3D",
    "MultiToolFaultEvent",
    "MultiToolConfig",
    "ToolSwapRecord",
    "MultiToolReport",
    "MultiToolStateMachine",
    "IdexConfig3D",
    "DeltaConfig3D",
    "Plant3DParams",
    "Trajectory3D",
    "Sim3DResult",
    "simulate_3d_plant",
]

Architecture3D = Literal[
    "corexy",
    "box_cartesian",
    "cartesian_bedslinger",
    "delta",
    "corexz",
    "idex",
    "toolchanger",
]

ZArchitecture3D = Literal[
    "belted_quad_z",
    "leadscrew_triple",
    "leadscrew_dual",
    "leadscrew_single",
    "delta_towers",
    "corexz_belted",
]

IdexMode = Literal["primary", "copy", "mirror"]

MultiToolSystemType = Literal["single", "toolchanger", "mmu", "indx", "idex"]

_GRAVITY_M_S2: float = 9.80665
_FILAMENT_DIAMETER_MM: float = 1.75
_FILAMENT_AREA_MM2: float = math.pi * (0.5 * _FILAMENT_DIAMETER_MM) ** 2


# ---------------------------------------------------------------------------
# 1. Multi-Z Mechanics, Leadscrew Wobble/Backlash & Bed-Mesh Surface
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ZDriveConfig3D:
    """3D Z-axis mechanical, multi-Z leveling, wobble, backlash, and Z-height modal config."""

    z_architecture: ZArchitecture3D = "belted_quad_z"
    is_flying_gantry: bool = True
    z_lead_mm: float = 40.0
    z_steps_per_mm: float = 400.0
    z_stiffness_n_per_m: float = 4.5e6
    z_damping_ratio: float = 0.08
    z_moving_mass_kg: float = 1.8
    z_wobble_xy_amp_um: float = 1.2
    z_wobble_z_amp_um: float = 0.6
    z_backlash_um: float = 3.0
    z_max_velocity_mm_s: float = 25.0
    z_max_accel_mm_s2: float = 300.0
    # Relative modal frequency drop across full Z travel (positive = softens at high Z)
    z_height_freq_drop_x_pct: float = 8.0
    z_height_freq_drop_y_pct: float = 10.0
    # Tall-part cantilever coupling factor (0 = rigid base, >0 = printed part height softens)
    part_cantilever_drop_pct: float = 0.0
    # Multi-Z motor pivot XY locations (mm) and probe XY points (mm)
    z_mount_points_xy_mm: tuple[tuple[float, float], ...] = (
        (-50.0, -50.0),
        (-50.0, 350.0),
        (350.0, 350.0),
        (350.0, -50.0),
    )
    z_probe_points_xy_mm: tuple[tuple[float, float], ...] = (
        (35.0, 35.0),
        (35.0, 265.0),
        (265.0, 265.0),
        (265.0, 35.0),
    )
    probe_repeatability_sigma_um: float = 1.5
    probe_tap_deflection_center_um: float = 3.0
    probe_tap_deflection_corner_um: float = 5.0
    # Residual uncompensated gantry/bed tilt after QGL or Z_TILT (mrad)
    residual_roll_mrad: float = 0.0
    residual_pitch_mrad: float = 0.0

    @classmethod
    def from_printer_spec(
        cls,
        spec: PrinterSpec,
        *,
        bed_fea: BedPlateFEAResult | None = None,
    ) -> "ZDriveConfig3D":
        """Hydrate 3D Z-drive configuration from a PrintSim ``PrinterSpec``."""
        bx_mm, by_mm, _bz_mm = (float(v) for v in spec.kinematics.build_volume_mm)
        arch = str(spec.architecture).lower()
        z_drive = str(spec.bed.z_drive).lower()
        z_mech = resolve_z_drive_mechanism(spec)
        kind = str(z_mech.get("kind", "leadscrew")).lower()
        lead_mm = float(z_mech.get("lead_mm", 4.0) or 4.0)
        if kind == "belt":
            lead_mm = float(z_mech.get("lead_mm", 40.0) or 40.0)

        is_flying = bool(getattr(spec, "is_flying_gantry", False))
        if arch == "delta":
            z_arch: ZArchitecture3D = "delta_towers"
            is_flying = False
        elif z_drive == "belted_quad_z":
            z_arch = "belted_quad_z"
            is_flying = True
        elif z_drive == "leadscrew_triple":
            z_arch = "leadscrew_triple"
            is_flying = False
        elif z_drive in ("leadscrew_dual", "leadscrew_dual_belt_sync"):
            z_arch = "leadscrew_dual"
            is_flying = False
        else:
            z_arch = "leadscrew_single"
            is_flying = False

        # Wobble and backlash from Z mechanism type
        mech_id = str(spec.bed.effective_z_leadscrew_type).lower()
        if "belt" in mech_id or kind == "belt":
            wobble_xy_um = 0.8
            wobble_z_um = 0.5
            backlash_um = 2.5
        elif "wobblex" in mech_id:
            wobble_xy_um = 0.6
            wobble_z_um = 1.5
            backlash_um = 4.0
        elif "sfu" in mech_id:
            wobble_xy_um = 1.5
            wobble_z_um = 1.0
            backlash_um = 3.0
        elif "brass" in mech_id:
            wobble_xy_um = 9.0
            wobble_z_um = 3.5
            backlash_um = 22.0
        elif "tr8x8" in mech_id:
            wobble_xy_um = 7.0
            wobble_z_um = 2.5
            backlash_um = 10.0
        else:
            # tr8x4_pom default
            wobble_xy_um = 3.5
            wobble_z_um = 1.5
            backlash_um = 6.0

        # Mount & probe layout
        margin_x = min(35.0, 0.15 * bx_mm)
        margin_y = min(35.0, 0.15 * by_mm)
        if z_arch == "belted_quad_z":
            mounts = (
                (-45.0, -45.0),
                (-45.0, by_mm + 45.0),
                (bx_mm + 45.0, by_mm + 45.0),
                (bx_mm + 45.0, -45.0),
            )
            probes = (
                (margin_x, margin_y),
                (margin_x, by_mm - margin_y),
                (bx_mm - margin_x, by_mm - margin_y),
                (bx_mm - margin_x, margin_y),
            )
            drop_x_pct = 9.5
            drop_y_pct = 11.5
        elif z_arch == "leadscrew_triple":
            mounts = (
                (-30.0, 15.0),
                (0.5 * bx_mm, by_mm + 35.0),
                (bx_mm + 30.0, 15.0),
            )
            probes = (
                (margin_x, margin_y),
                (0.5 * bx_mm, by_mm - margin_y),
                (bx_mm - margin_x, margin_y),
            )
            drop_x_pct = 2.5
            drop_y_pct = 3.0
        elif z_arch == "delta_towers":
            towers = _delta_towers_xy(spec)
            mounts = tuple((float(t[0] + 0.5 * bx_mm), float(t[1] + 0.5 * by_mm)) for t in towers)
            r_probe = 0.35 * min(bx_mm, by_mm)
            probes = tuple(
                (
                    0.5 * bx_mm + r_probe * math.cos(math.radians(a)),
                    0.5 * by_mm + r_probe * math.sin(math.radians(a)),
                )
                for a in (90.0, 210.0, 330.0)
            )
            drop_x_pct = 4.0
            drop_y_pct = 4.0
        else:
            mounts = (
                (-25.0, 0.5 * by_mm),
                (bx_mm + 25.0, 0.5 * by_mm),
            )
            probes = (
                (margin_x, 0.5 * by_mm),
                (bx_mm - margin_x, 0.5 * by_mm),
            )
            drop_x_pct = 12.0 if arch == "cartesian_bedslinger" else 4.0
            drop_y_pct = 6.0 if arch == "cartesian_bedslinger" else 4.0

        part_cantilever_pct = 8.0 if arch == "cartesian_bedslinger" else 2.0
        z_mass_kg = max(0.4, float(spec.bed.mass_g) * 1e-3) if not is_flying else 1.6

        probe_c_um = float(bed_fea.probe_center_deflection_um) if bed_fea is not None else 3.0
        probe_e_um = float(bed_fea.probe_corner_deflection_um) if bed_fea is not None else 5.0
        k_z = float(z_mech.get("axial_stiffness_n_per_mm", 4500.0) or 4500.0) * 1000.0

        return cls(
            z_architecture=z_arch,
            is_flying_gantry=is_flying,
            z_lead_mm=lead_mm,
            z_steps_per_mm=max(50.0, (200.0 * 16.0) / max(lead_mm, 0.5)),
            z_stiffness_n_per_m=max(1.0e5, k_z),
            z_moving_mass_kg=z_mass_kg,
            z_wobble_xy_amp_um=wobble_xy_um,
            z_wobble_z_amp_um=wobble_z_um,
            z_backlash_um=backlash_um,
            z_max_velocity_mm_s=float(spec.kinematics.max_z_velocity_mm_s),
            z_max_accel_mm_s2=float(spec.kinematics.max_z_accel_mm_s2),
            z_height_freq_drop_x_pct=drop_x_pct,
            z_height_freq_drop_y_pct=drop_y_pct,
            part_cantilever_drop_pct=part_cantilever_pct,
            z_mount_points_xy_mm=mounts,
            z_probe_points_xy_mm=probes,
            probe_tap_deflection_center_um=probe_c_um,
            probe_tap_deflection_corner_um=probe_e_um,
        )

    def freq_scale_at_z(self, z_mm: float, z_max_mm: float, axis: str) -> float:
        """Compute modal frequency multiplier ``f(z) / f(0)`` at height ``z_mm``.

        Models both frame/gantry Z-height compliance evolution (e.g. Voron 2.4
        flying gantry climbing away from base extrusions, or bedslinger Z-column
        bending) and tall-part overhang flexibility.
        """
        frac = min(max(float(z_mm) / max(float(z_max_mm), 1.0), 0.0), 1.25)
        drop_pct = (
            self.z_height_freq_drop_y_pct
            if axis.lower() == "y"
            else self.z_height_freq_drop_x_pct
        )
        total_drop = max(0.0, min(0.65, (drop_pct + self.part_cantilever_drop_pct) * 0.01))
        # Stiffness drops smoothly as 1 / (1 + alpha * (z/Z)^2) -> f ~ 1 / sqrt(...)
        target_ratio = max(0.35, 1.0 - total_drop)
        alpha = (1.0 / (target_ratio * target_ratio)) - 1.0
        return 1.0 / math.sqrt(1.0 + alpha * frac * frac)


@dataclasses.dataclass
class BedMeshSurface3D:
    """2D heated bed surface topography & Klipper-style bed-mesh Z compensation."""

    x_coords_mm: np.ndarray
    y_coords_mm: np.ndarray
    true_surface_um: np.ndarray  # shape (ny, nx): actual physical bed height error
    measured_mesh_um: np.ndarray  # shape (ny, nx): probed mesh stored in firmware
    compensation_enabled: bool = True
    fade_start_mm: float = 1.0
    fade_end_mm: float = 10.0
    fade_target_um: float = 0.0
    source: str = "flat"

    @classmethod
    def flat(cls, bx_mm: float = 300.0, by_mm: float = 300.0, n: int = 5) -> "BedMeshSurface3D":
        xs = np.linspace(0.0, float(bx_mm), max(n, 2))
        ys = np.linspace(0.0, float(by_mm), max(n, 2))
        zeros = np.zeros((len(ys), len(xs)), dtype=float)
        return cls(
            x_coords_mm=xs,
            y_coords_mm=ys,
            true_surface_um=zeros.copy(),
            measured_mesh_um=zeros.copy(),
            source="flat",
        )

    @classmethod
    def from_bed_plate_fea(
        cls,
        spec: PrinterSpec,
        bed_fea: BedPlateFEAResult | None = None,
        *,
        probe_noise_um: float = 1.5,
        seed: int = 42,
        compensation_enabled: bool = True,
        fade_start_mm: float = 1.0,
        fade_end_mm: float = 10.0,
    ) -> "BedMeshSurface3D":
        """Hydrate true bed surface & probed mesh from PrintSim's MITC4 bed plate FEA."""
        res = bed_fea if bed_fea is not None else solve_bed_plate_fem(spec)
        bx_mm, by_mm = float(spec.bed.size_mm[0]), float(spec.bed.size_mm[1])
        xs = (np.asarray(res.grid_x_rel, dtype=float) + 0.5) * bx_mm
        ys = (np.asarray(res.grid_y_rel, dtype=float) + 0.5) * by_mm
        true_z = np.asarray(res.z_total_um, dtype=float).reshape((int(res.grid_ny), int(res.grid_nx)))

        # Probing includes localized nozzle/probe tap compliance (center vs corner) + noise
        rng = np.random.default_rng(seed)
        xx, yy = np.meshgrid(
            np.asarray(res.grid_x_rel, dtype=float),
            np.asarray(res.grid_y_rel, dtype=float),
        )
        r_rel = np.clip(np.hypot(xx, yy) / math.sqrt(0.5), 0.0, 1.0)
        tap_bias_um = (
            float(res.probe_center_deflection_um) * (1.0 - r_rel)
            + float(res.probe_corner_deflection_um) * r_rel
        )
        # Tap pushes the bed down slightly during probing, biasing measured mesh negative
        # relative to unloaded bed; normalize mean so Z=0 homing removes the average offset.
        tap_bias_centered = tap_bias_um - float(np.mean(tap_bias_um))
        measured_z = (
            true_z
            - tap_bias_centered
            + rng.normal(0.0, max(float(probe_noise_um), 0.0), size=true_z.shape)
        )
        return cls(
            x_coords_mm=xs,
            y_coords_mm=ys,
            true_surface_um=true_z,
            measured_mesh_um=measured_z,
            compensation_enabled=compensation_enabled,
            fade_start_mm=fade_start_mm,
            fade_end_mm=fade_end_mm,
            source="bed_plate_fem",
        )

    @staticmethod
    def _bilinear_grid(
        xs: np.ndarray, ys: np.ndarray, grid: np.ndarray, x_mm: np.ndarray, y_mm: np.ndarray
    ) -> np.ndarray:
        xc = np.clip(x_mm, float(xs[0]), float(xs[-1]))
        yc = np.clip(y_mm, float(ys[0]), float(ys[-1]))
        ix = np.clip(np.searchsorted(xs, xc, side="right") - 1, 0, len(xs) - 2)
        iy = np.clip(np.searchsorted(ys, yc, side="right") - 1, 0, len(ys) - 2)
        tx = (xc - xs[ix]) / np.maximum(xs[ix + 1] - xs[ix], 1e-12)
        ty = (yc - ys[iy]) / np.maximum(ys[iy + 1] - ys[iy], 1e-12)
        z00 = grid[iy, ix]
        z10 = grid[iy, ix + 1]
        z01 = grid[iy + 1, ix]
        z11 = grid[iy + 1, ix + 1]
        return (
            (1.0 - tx) * (1.0 - ty) * z00
            + tx * (1.0 - ty) * z10
            + (1.0 - tx) * ty * z01
            + tx * ty * z11
        )

    def sample_true_surface_um(self, x_mm: np.ndarray, y_mm: np.ndarray) -> np.ndarray:
        """Evaluate true physical bed height deviation (um) at ``(x_mm, y_mm)``."""
        return self._bilinear_grid(
            self.x_coords_mm, self.y_coords_mm, self.true_surface_um, x_mm, y_mm
        )

    def sample_mesh_compensation_um(
        self, x_mm: np.ndarray, y_mm: np.ndarray, z_cmd_mm: np.ndarray
    ) -> np.ndarray:
        """Evaluate Klipper-style bed-mesh Z offset with linear fade-out (um)."""
        if not self.compensation_enabled:
            return np.zeros_like(z_cmd_mm, dtype=float)
        mesh_z = self._bilinear_grid(
            self.x_coords_mm, self.y_coords_mm, self.measured_mesh_um, x_mm, y_mm
        )
        if self.fade_end_mm <= self.fade_start_mm:
            return mesh_z
        fade_frac = np.clip(
            (z_cmd_mm - self.fade_start_mm) / (self.fade_end_mm - self.fade_start_mm),
            0.0,
            1.0,
        )
        return (1.0 - fade_frac) * mesh_z + fade_frac * float(self.fade_target_um)


# ---------------------------------------------------------------------------
# 2. Multi-Z Leveling Solvers (4-Z QGL & 3-Z Trident Z-Tilt)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MultiZLevelingIteration:
    """Single probe-and-adjust pass during QGL or Z_TILT_ADJUST."""

    iteration: int
    probed_z_um: list[float]
    probe_spread_um: float
    corner_adjustments_mm: list[float]
    residual_corners_um: list[float]


@dataclasses.dataclass
class MultiZLevelingResult:
    """Outcome of a 4-Z QGL (Voron 2.4) or 3-Z Z_TILT_ADJUST (Trident) cycle."""

    method: str  # "quad_gantry_level" | "z_tilt_adjust"
    converged: bool
    iterations: int
    initial_spread_um: float
    final_spread_um: float
    retry_tolerance_um: float
    final_corner_errors_um: list[float]
    residual_roll_mrad: float
    residual_pitch_mrad: float
    history: list[MultiZLevelingIteration]

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "converged": bool(self.converged),
            "iterations": int(self.iterations),
            "initial_spread_um": round(self.initial_spread_um, 3),
            "final_spread_um": round(self.final_spread_um, 3),
            "retry_tolerance_um": round(self.retry_tolerance_um, 3),
            "final_corner_errors_um": [round(v, 3) for v in self.final_corner_errors_um],
            "residual_roll_mrad": round(self.residual_roll_mrad, 5),
            "residual_pitch_mrad": round(self.residual_pitch_mrad, 5),
            "history_count": len(self.history),
        }


def _eval_quad_gantry_height_mm(
    corners_xy_mm: np.ndarray,
    corner_z_mm: np.ndarray,
    query_xy_mm: np.ndarray,
) -> np.ndarray:
    """Evaluate bilinear height z(x, y) = c0 + c1*x + c2*y + c3*x*y at query points."""
    cx = corners_xy_mm[:, 0]
    cy = corners_xy_mm[:, 1]
    basis = np.column_stack([np.ones(4), cx, cy, cx * cy])
    coeffs = np.linalg.solve(basis, corner_z_mm)
    qx = query_xy_mm[:, 0]
    qy = query_xy_mm[:, 1]
    q_basis = np.column_stack([np.ones(len(qx)), qx, qy, qx * qy])
    return q_basis @ coeffs


def _fit_plane_roll_pitch_mrad(
    pts_xy_mm: np.ndarray, z_mm: np.ndarray
) -> tuple[float, float]:
    """Fit z = c0 + sx*x + sy*y and return (roll_mrad, pitch_mrad)."""
    basis = np.column_stack([np.ones(len(pts_xy_mm)), pts_xy_mm[:, 0], pts_xy_mm[:, 1]])
    coeffs, _, _, _ = np.linalg.lstsq(basis, z_mm, rcond=None)
    # slope dz/dx in mm/mm == rad -> *1000 == mrad
    return float(coeffs[1] * 1000.0), float(coeffs[2] * 1000.0)


def run_quad_gantry_level(
    z_cfg: ZDriveConfig3D,
    initial_corner_skew_mm: Sequence[float] = (0.45, -0.30, 0.55, -0.20),
    *,
    retry_tolerance_um: float = 7.5,
    max_retries: int = 8,
    bed_mesh: BedMeshSurface3D | None = None,
    seed: int = 101,
) -> MultiZLevelingResult:
    """Simulate Voron 2.4 4-Z flying-gantry Quad Gantry Leveling (QGL).

    Follows Klipper's ``quad_gantry_level.py`` bilinear gantry geometry:
    1. Probes the 4 bed corners (including optional bed-plate surface warp,
       probe tap deflection, and Gaussian probe repeatability noise).
    2. Fits the bilinear gantry surface from the 4 probe points and projects
       adjustments out to the 4 Z-belt gantry corners.
    3. Quantizes motor steps and models Z-belt backlash on direction reversals.
    4. Iterates until ``max(probed) - min(probed) <= retry_tolerance_um``.
    """
    if len(initial_corner_skew_mm) != 4:
        raise ValueError("QGL requires exactly 4 corner skew values (Z0, Z1, Z2, Z3)")
    if len(z_cfg.z_mount_points_xy_mm) != 4 or len(z_cfg.z_probe_points_xy_mm) != 4:
        raise ValueError("QGL requires 4 gantry mount points and 4 probe points")

    mounts = np.asarray(z_cfg.z_mount_points_xy_mm, dtype=float)
    probes = np.asarray(z_cfg.z_probe_points_xy_mm, dtype=float)
    corner_z = np.asarray(initial_corner_skew_mm, dtype=float).copy()
    corner_z -= float(np.mean(corner_z))
    rng = np.random.default_rng(seed)

    step_mm = 1.0 / max(float(z_cfg.z_steps_per_mm), 1.0)
    backlash_mm = max(float(z_cfg.z_backlash_um), 0.0) * 1e-3
    last_dir = np.zeros(4, dtype=float)
    history: list[MultiZLevelingIteration] = []
    initial_spread_um = float((np.max(corner_z) - np.min(corner_z)) * 1000.0)
    converged = False
    final_spread_um = initial_spread_um

    # Build projection matrix from probe points to corner mounts
    p_basis = np.column_stack([np.ones(4), probes[:, 0], probes[:, 1], probes[:, 0] * probes[:, 1]])
    m_basis = np.column_stack([np.ones(4), mounts[:, 0], mounts[:, 1], mounts[:, 0] * mounts[:, 1]])
    proj_probe_to_mount = m_basis @ np.linalg.inv(p_basis)

    for it in range(1, max(int(max_retries), 1) + 1):
        gantry_at_probes = _eval_quad_gantry_height_mm(mounts, corner_z, probes)
        bed_at_probes = (
            bed_mesh.sample_true_surface_um(probes[:, 0], probes[:, 1]) * 1e-3
            if bed_mesh is not None
            else np.zeros(4, dtype=float)
        )
        noise_mm = rng.normal(0.0, max(float(z_cfg.probe_repeatability_sigma_um), 0.0) * 1e-3, size=4)
        # Relative height difference gantry - bed measured by nozzle/probe
        probed_mm = gantry_at_probes - bed_at_probes + noise_mm
        probed_centered_mm = probed_mm - float(np.mean(probed_mm))
        spread_um = float((np.max(probed_centered_mm) - np.min(probed_centered_mm)) * 1000.0)
        if it == 1:
            initial_spread_um = spread_um
        final_spread_um = spread_um

        if spread_um <= retry_tolerance_um:
            converged = True
            history.append(
                MultiZLevelingIteration(
                    iteration=it,
                    probed_z_um=(probed_centered_mm * 1000.0).tolist(),
                    probe_spread_um=spread_um,
                    corner_adjustments_mm=[0.0, 0.0, 0.0, 0.0],
                    residual_corners_um=(corner_z * 1000.0).tolist(),
                )
            )
            break

        # Compute exact corner adjustments to zero the probed skew (with slight damping 0.92 for belt compliance)
        raw_adj = -0.92 * (proj_probe_to_mount @ probed_centered_mm)
        raw_adj -= float(np.mean(raw_adj))
        applied_adj = np.zeros(4, dtype=float)
        for j in range(4):
            q_adj = round(float(raw_adj[j]) / step_mm) * step_mm
            d = 1.0 if q_adj > 0.0 else (-1.0 if q_adj < 0.0 else 0.0)
            lost = 0.0
            if d != 0.0 and last_dir[j] != 0.0 and d != last_dir[j]:
                lost = min(abs(q_adj), backlash_mm) * d
            if d != 0.0:
                last_dir[j] = d
            applied_adj[j] = q_adj - lost
        corner_z = corner_z + applied_adj
        corner_z -= float(np.mean(corner_z))

        history.append(
            MultiZLevelingIteration(
                iteration=it,
                probed_z_um=(probed_centered_mm * 1000.0).tolist(),
                probe_spread_um=spread_um,
                corner_adjustments_mm=applied_adj.tolist(),
                residual_corners_um=(corner_z * 1000.0).tolist(),
            )
        )

    roll_mrad, pitch_mrad = _fit_plane_roll_pitch_mrad(mounts, corner_z)
    return MultiZLevelingResult(
        method="quad_gantry_level",
        converged=converged,
        iterations=len(history),
        initial_spread_um=initial_spread_um,
        final_spread_um=final_spread_um,
        retry_tolerance_um=float(retry_tolerance_um),
        final_corner_errors_um=(corner_z * 1000.0).tolist(),
        residual_roll_mrad=roll_mrad,
        residual_pitch_mrad=pitch_mrad,
        history=history,
    )


def run_z_tilt_adjust(
    z_cfg: ZDriveConfig3D,
    initial_leadscrew_tilt_mm: Sequence[float] = (0.60, -0.35, -0.25),
    *,
    retry_tolerance_um: float = 7.5,
    max_retries: int = 8,
    bed_mesh: BedMeshSurface3D | None = None,
    seed: int = 202,
) -> MultiZLevelingResult:
    """Simulate 3-Z Trident / RatRig ``Z_TILT_ADJUST`` bed plane leveling.

    Probes 3+ points on the bed, fits the rigid bed plane ``z = c0 + cx*x + cy*y``
    via least squares, projects corrective moves onto the 3 Z leadscrew pivots,
    applies leadscrew step quantization & nut backlash, and iterates until
    convergence.
    """
    n_screws = len(initial_leadscrew_tilt_mm)
    if n_screws < 2:
        raise ValueError("Z_TILT_ADJUST requires at least 2 Z leadscrews")
    if len(z_cfg.z_mount_points_xy_mm) != n_screws:
        raise ValueError(
            f"Mismatch between initial_leadscrew_tilt_mm ({n_screws}) and "
            f"z_mount_points_xy_mm ({len(z_cfg.z_mount_points_xy_mm)})"
        )
    if len(z_cfg.z_probe_points_xy_mm) < n_screws:
        raise ValueError("Z_TILT_ADJUST requires at least as many probe points as Z screws")

    mounts = np.asarray(z_cfg.z_mount_points_xy_mm, dtype=float)
    probes = np.asarray(z_cfg.z_probe_points_xy_mm, dtype=float)
    screw_z = np.asarray(initial_leadscrew_tilt_mm, dtype=float).copy()
    screw_z -= float(np.mean(screw_z))
    rng = np.random.default_rng(seed)

    step_mm = 1.0 / max(float(z_cfg.z_steps_per_mm), 1.0)
    backlash_mm = max(float(z_cfg.z_backlash_um), 0.0) * 1e-3
    last_dir = np.zeros(n_screws, dtype=float)
    history: list[MultiZLevelingIteration] = []
    initial_spread_um = float((np.max(screw_z) - np.min(screw_z)) * 1000.0)
    final_spread_um = initial_spread_um
    converged = False

    m_plane = np.column_stack([np.ones(n_screws), mounts[:, 0], mounts[:, 1]])
    p_plane = np.column_stack([np.ones(len(probes)), probes[:, 0], probes[:, 1]])

    for it in range(1, max(int(max_retries), 1) + 1):
        # Current rigid bed plane from leadscrew heights
        plane_coeffs, _, _, _ = np.linalg.lstsq(m_plane, screw_z, rcond=None)
        bed_plane_at_probes = p_plane @ plane_coeffs
        warp_at_probes = (
            bed_mesh.sample_true_surface_um(probes[:, 0], probes[:, 1]) * 1e-3
            if bed_mesh is not None
            else np.zeros(len(probes), dtype=float)
        )
        noise_mm = rng.normal(
            0.0, max(float(z_cfg.probe_repeatability_sigma_um), 0.0) * 1e-3, size=len(probes)
        )
        probed_mm = bed_plane_at_probes + warp_at_probes + noise_mm
        probed_centered_mm = probed_mm - float(np.mean(probed_mm))
        spread_um = float((np.max(probed_centered_mm) - np.min(probed_centered_mm)) * 1000.0)
        if it == 1:
            initial_spread_um = spread_um
        final_spread_um = spread_um

        if spread_um <= retry_tolerance_um:
            converged = True
            history.append(
                MultiZLevelingIteration(
                    iteration=it,
                    probed_z_um=(probed_centered_mm * 1000.0).tolist(),
                    probe_spread_um=spread_um,
                    corner_adjustments_mm=[0.0] * n_screws,
                    residual_corners_um=(screw_z * 1000.0).tolist(),
                )
            )
            break

        # Fit plane to probed points & project correction to leadscrew pivots
        fit_coeffs, _, _, _ = np.linalg.lstsq(p_plane, probed_centered_mm, rcond=None)
        raw_adj = -(m_plane @ fit_coeffs)
        raw_adj -= float(np.mean(raw_adj))
        applied_adj = np.zeros(n_screws, dtype=float)
        for j in range(n_screws):
            q_adj = round(float(raw_adj[j]) / step_mm) * step_mm
            d = 1.0 if q_adj > 0.0 else (-1.0 if q_adj < 0.0 else 0.0)
            lost = 0.0
            if d != 0.0 and last_dir[j] != 0.0 and d != last_dir[j]:
                lost = min(abs(q_adj), backlash_mm) * d
            if d != 0.0:
                last_dir[j] = d
            applied_adj[j] = q_adj - lost

        screw_z = screw_z + applied_adj
        screw_z -= float(np.mean(screw_z))
        history.append(
            MultiZLevelingIteration(
                iteration=it,
                probed_z_um=(probed_centered_mm * 1000.0).tolist(),
                probe_spread_um=spread_um,
                corner_adjustments_mm=applied_adj.tolist(),
                residual_corners_um=(screw_z * 1000.0).tolist(),
            )
        )

    roll_mrad, pitch_mrad = _fit_plane_roll_pitch_mrad(mounts, screw_z)
    return MultiZLevelingResult(
        method="z_tilt_adjust",
        converged=converged,
        iterations=len(history),
        initial_spread_um=initial_spread_um,
        final_spread_um=final_spread_um,
        retry_tolerance_um=float(retry_tolerance_um),
        final_corner_errors_um=(screw_z * 1000.0).tolist(),
        residual_roll_mrad=roll_mrad,
        residual_pitch_mrad=pitch_mrad,
        history=history,
    )


# ---------------------------------------------------------------------------
# 3. Toolchanger / MMU / INDX State Machine
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ToolSpec3D:
    """Physical and thermal specification for a single toolhead or MMU lane."""

    tool_index: int
    name: str = "T0"
    mass_g: float = 280.0
    nozzle_diameter_mm: float = 0.4
    offset_x_mm: float = 0.0
    offset_y_mm: float = 0.0
    offset_z_mm: float = 0.0
    active_temp_c: float = 215.0
    standby_temp_c: float = 170.0
    retraction_mm: float = 0.8
    filament_density_g_cm3: float = 1.24


@dataclasses.dataclass
class MultiToolFaultEvent:
    """Injected filament runout or tangle fault for multi-tool/MMU SIL testing."""

    fault_type: Literal["runout", "tangle"]
    trigger_time_s: float
    tool_index: int = 0
    recoverable: bool = True
    recovery_delay_s: float = 12.0


@dataclasses.dataclass
class MultiToolConfig:
    """Configuration for Toolchanger, MMU (ERCF/BoxTurtle), INDX, or IDEX tool state machine."""

    system_type: MultiToolSystemType = "single"
    tools: tuple[ToolSpec3D, ...] = (ToolSpec3D(tool_index=0, name="T0"),)
    dock_time_s: float = 3.2
    pick_time_s: float = 3.0
    unload_time_s: float = 18.0  # MMU filament tip-form + retract
    load_time_s: float = 16.0  # MMU filament push to hotend
    reheat_rate_c_per_s: float = 6.5  # INDX inductive ~22 C/s, cartridge ~6.5 C/s
    purge_volume_mm3: float = 18.0  # Toolchanger/INDX prime; MMU typically 90-180 mm^3
    wipe_time_s: float = 1.2
    dock_repeatability_xy_sigma_um: float = 8.0
    dock_repeatability_z_sigma_um: float = 4.0
    ooze_base_volume_mm3: float = 1.8
    ooze_tau_s: float = 22.0
    ooze_retract_suppression_per_mm: float = 0.35
    fault_events: tuple[MultiToolFaultEvent, ...] = ()

    @classmethod
    def preset(cls, system_type: MultiToolSystemType, num_tools: int = 4) -> "MultiToolConfig":
        """Build a physically grounded preset for ``toolchanger``, ``mmu``, ``indx``, or ``idex``."""
        n = max(int(num_tools), 1)
        if system_type == "toolchanger":
            tools = tuple(
                ToolSpec3D(
                    tool_index=i,
                    name=f"T{i}",
                    mass_g=260.0 + 15.0 * (i % 2),
                    active_temp_c=220.0,
                    standby_temp_c=165.0,
                    retraction_mm=1.2,
                )
                for i in range(n)
            )
            return cls(
                system_type="toolchanger",
                tools=tools,
                dock_time_s=3.0,
                pick_time_s=2.8,
                reheat_rate_c_per_s=7.0,
                purge_volume_mm3=14.0,
                wipe_time_s=1.0,
                dock_repeatability_xy_sigma_um=7.5,
                dock_repeatability_z_sigma_um=3.5,
                ooze_base_volume_mm3=1.6,
            )
        if system_type == "indx":
            tools = tuple(
                ToolSpec3D(
                    tool_index=i,
                    name=f"INDX_T{i}",
                    mass_g=165.0,
                    active_temp_c=220.0,
                    standby_temp_c=150.0,
                    retraction_mm=1.0,
                )
                for i in range(n)
            )
            return cls(
                system_type="indx",
                tools=tools,
                dock_time_s=1.4,
                pick_time_s=1.4,
                reheat_rate_c_per_s=24.0,
                purge_volume_mm3=10.0,
                wipe_time_s=0.8,
                dock_repeatability_xy_sigma_um=5.0,
                dock_repeatability_z_sigma_um=2.5,
                ooze_base_volume_mm3=0.9,
            )
        if system_type == "mmu":
            tools = tuple(
                ToolSpec3D(
                    tool_index=i,
                    name=f"MMU_Lane{i}",
                    mass_g=280.0,
                    active_temp_c=215.0,
                    standby_temp_c=215.0,
                    retraction_mm=2.5,
                )
                for i in range(n)
            )
            return cls(
                system_type="mmu",
                tools=tools,
                unload_time_s=19.0,
                load_time_s=17.0,
                reheat_rate_c_per_s=8.0,
                purge_volume_mm3=120.0,
                wipe_time_s=1.5,
                dock_repeatability_xy_sigma_um=0.0,
                dock_repeatability_z_sigma_um=0.0,
                ooze_base_volume_mm3=2.2,
            )
        if system_type == "idex":
            tools = tuple(
                ToolSpec3D(
                    tool_index=i,
                    name=f"IDEX_T{i}",
                    mass_g=295.0,
                    active_temp_c=215.0,
                    standby_temp_c=175.0,
                    retraction_mm=1.0,
                )
                for i in range(min(max(n, 2), 2))
            )
            return cls(
                system_type="idex",
                tools=tools,
                dock_time_s=1.2,
                pick_time_s=1.2,
                reheat_rate_c_per_s=6.5,
                purge_volume_mm3=16.0,
                wipe_time_s=0.9,
                dock_repeatability_xy_sigma_um=2.5,
                dock_repeatability_z_sigma_um=2.0,
                ooze_base_volume_mm3=1.8,
            )
        return cls(system_type="single")


@dataclasses.dataclass
class ToolSwapRecord:
    """Telemetry record for a single tool/filament swap transition."""

    time_s: float
    from_tool: int
    to_tool: int
    states_visited: list[str]
    swap_duration_s: float
    reheat_duration_s: float
    purge_volume_mm3: float
    ooze_volume_mm3: float
    dock_error_x_um: float
    dock_error_y_um: float
    dock_error_z_um: float


@dataclasses.dataclass
class MultiToolReport:
    """Aggregated report from the Toolchanger / MMU / INDX state machine."""

    system_type: str
    final_state: str
    active_tool: int
    swap_count: int
    total_swap_time_s: float
    total_purge_volume_mm3: float
    total_purge_mass_g: float
    total_ooze_volume_mm3: float
    max_dock_error_xy_um: float
    max_dock_error_z_um: float
    runout_events: int
    tangle_events: int
    fault_recovery_time_s: float
    aborted: bool
    state_trace: list[str]
    swaps: list[ToolSwapRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_type": self.system_type,
            "final_state": self.final_state,
            "active_tool": int(self.active_tool),
            "swap_count": int(self.swap_count),
            "total_swap_time_s": round(self.total_swap_time_s, 3),
            "total_purge_volume_mm3": round(self.total_purge_volume_mm3, 3),
            "total_purge_mass_g": round(self.total_purge_mass_g, 3),
            "total_ooze_volume_mm3": round(self.total_ooze_volume_mm3, 4),
            "max_dock_error_xy_um": round(self.max_dock_error_xy_um, 3),
            "max_dock_error_z_um": round(self.max_dock_error_z_um, 3),
            "runout_events": int(self.runout_events),
            "tangle_events": int(self.tangle_events),
            "fault_recovery_time_s": round(self.fault_recovery_time_s, 3),
            "aborted": bool(self.aborted),
            "state_trace": list(self.state_trace),
        }


class MultiToolStateMachine:
    """Deterministic Toolchanger / MMU / INDX / IDEX operational state machine.

    Tracks per-tool nozzle temperature, park-duration Hagen-Poiseuille ooze,
    kinematic dock repeatability, purge waste, and filament runout/tangle faults.
    """

    def __init__(self, config: MultiToolConfig, *, seed: int = 303) -> None:
        self.config = config
        self._rng = np.random.default_rng(seed)
        self.state: str = "IDLE"
        self.state_trace: list[str] = ["IDLE"]
        self.active_tool: int = config.tools[0].tool_index if config.tools else 0
        self._tool_map: dict[int, ToolSpec3D] = {t.tool_index: t for t in config.tools}
        self._last_active_time_s: dict[int, float] = {
            t.tool_index: 0.0 for t in config.tools
        }
        self._tool_temp_c: dict[int, float] = {
            t.tool_index: (
                t.active_temp_c if t.tool_index == self.active_tool else t.standby_temp_c
            )
            for t in config.tools
        }
        self._dock_offset_um: dict[int, tuple[float, float, float]] = {
            t.tool_index: (0.0, 0.0, 0.0) for t in config.tools
        }
        self.swaps: list[ToolSwapRecord] = []
        self.runout_events: int = 0
        self.tangle_events: int = 0
        self.fault_recovery_time_s: float = 0.0
        self.aborted: bool = False
        self._triggered_faults: set[int] = set()

    def _transition(self, new_state: str, local_trace: list[str] | None = None) -> None:
        self.state = new_state
        self.state_trace.append(new_state)
        if local_trace is not None:
            local_trace.append(new_state)

    def get_tool(self, tool_index: int) -> ToolSpec3D:
        if tool_index in self._tool_map:
            return self._tool_map[tool_index]
        return ToolSpec3D(tool_index=tool_index, name=f"T{tool_index}")

    def current_dock_error_um(self) -> tuple[float, float, float]:
        return self._dock_offset_um.get(self.active_tool, (0.0, 0.0, 0.0))

    def start_print(self) -> None:
        if self.state == "IDLE":
            self._transition("PRINTING")

    def _compute_ooze_mm3(self, tool: ToolSpec3D, park_duration_s: float) -> float:
        """Hagen-Poiseuille residual melt-pressure ooze reduced by retraction & cooling."""
        if park_duration_s <= 0.0:
            return 0.0
        retract_factor = math.exp(
            -max(tool.retraction_mm, 0.0) * max(self.config.ooze_retract_suppression_per_mm, 0.0)
        )
        # Viscosity rises sharply when standby temp is cooler than active print temp
        dt_cool = max(0.0, tool.active_temp_c - tool.standby_temp_c)
        temp_factor = math.exp(-dt_cool / 45.0)
        time_factor = 1.0 - math.exp(-park_duration_s / max(self.config.ooze_tau_s, 1.0))
        return float(self.config.ooze_base_volume_mm3 * retract_factor * temp_factor * time_factor)

    def execute_tool_change(self, target_tool: int, at_time_s: float) -> ToolSwapRecord | None:
        """Run a full tool/filament swap sequence and return its telemetry record."""
        if self.aborted or target_tool == self.active_tool:
            return None

        old_tool = self.get_tool(self.active_tool)
        new_tool = self.get_tool(target_tool)
        visited: list[str] = []
        sys_type = self.config.system_type

        self._transition("RETRACTING", visited)
        retract_s = max(0.15, old_tool.retraction_mm / 35.0)

        # Compute park duration & standby ooze of the incoming tool
        park_s = max(0.0, float(at_time_s) - self._last_active_time_s.get(target_tool, 0.0))
        ooze_mm3 = self._compute_ooze_mm3(new_tool, park_s)

        if sys_type == "mmu":
            self._transition("UNLOADING", visited)
            self._transition("LOADING", visited)
            mech_s = float(self.config.unload_time_s + self.config.load_time_s)
            dock_err = (0.0, 0.0, 0.0)
            reheat_s = 0.0
        else:
            self._transition("DOCKING", visited)
            self._transition("PICKING", visited)
            mech_s = float(self.config.dock_time_s + self.config.pick_time_s)
            curr_temp = self._tool_temp_c.get(target_tool, new_tool.standby_temp_c)
            dt_heat = max(0.0, new_tool.active_temp_c - curr_temp)
            reheat_s = dt_heat / max(float(self.config.reheat_rate_c_per_s), 0.5)
            if reheat_s > 0.05:
                self._transition("HEATING", visited)
            dock_err = (
                float(self._rng.normal(0.0, self.config.dock_repeatability_xy_sigma_um)),
                float(self._rng.normal(0.0, self.config.dock_repeatability_xy_sigma_um)),
                float(self._rng.normal(0.0, self.config.dock_repeatability_z_sigma_um)),
            )

        self._transition("PURGING", visited)
        purge_mm3 = float(self.config.purge_volume_mm3) + ooze_mm3
        # Typical purge volumetric flow ~12 mm^3/s
        purge_s = purge_mm3 / 12.0

        self._transition("WIPING", visited)
        wipe_s = float(self.config.wipe_time_s)

        self._transition("RESUMING", visited)
        self._transition("PRINTING", visited)

        total_s = retract_s + mech_s + reheat_s + purge_s + wipe_s
        self._last_active_time_s[self.active_tool] = float(at_time_s)
        self._tool_temp_c[self.active_tool] = old_tool.standby_temp_c
        self._tool_temp_c[target_tool] = new_tool.active_temp_c
        self._dock_offset_um[target_tool] = dock_err

        rec = ToolSwapRecord(
            time_s=float(at_time_s),
            from_tool=self.active_tool,
            to_tool=target_tool,
            states_visited=visited,
            swap_duration_s=total_s,
            reheat_duration_s=reheat_s,
            purge_volume_mm3=purge_mm3,
            ooze_volume_mm3=ooze_mm3,
            dock_error_x_um=dock_err[0],
            dock_error_y_um=dock_err[1],
            dock_error_z_um=dock_err[2],
        )
        self.active_tool = target_tool
        self.swaps.append(rec)
        return rec

    def check_and_handle_faults(self, at_time_s: float) -> bool:
        """Trigger any scheduled runout/tangle faults at or before ``at_time_s``.

        Returns True if a fault aborted the print.
        """
        for idx, ev in enumerate(self.config.fault_events):
            if idx in self._triggered_faults:
                continue
            if at_time_s + 1e-12 < ev.trigger_time_s:
                continue
            if ev.tool_index != self.active_tool and self.config.system_type != "single":
                # Trigger anyway if single-nozzle MMU or matching active tool
                if self.config.system_type != "mmu":
                    continue
            self._triggered_faults.add(idx)
            if ev.fault_type == "runout":
                self.runout_events += 1
                self._transition("RUNOUT_PAUSED")
            else:
                self.tangle_events += 1
                self._transition("TANGLE_PAUSED")

            if ev.recoverable:
                self._transition("RECOVERY")
                self.fault_recovery_time_s += max(float(ev.recovery_delay_s), 0.0)
                self._transition("PURGING")
                self._transition("RESUMING")
                self._transition("PRINTING")
            else:
                self.aborted = True
                self._transition("ABORTED")
                return True
        return self.aborted

    def build_report(self) -> MultiToolReport:
        total_swap_s = sum(s.swap_duration_s for s in self.swaps)
        total_purge_mm3 = sum(s.purge_volume_mm3 for s in self.swaps)
        total_ooze_mm3 = sum(s.ooze_volume_mm3 for s in self.swaps)
        avg_rho = float(
            np.mean([t.filament_density_g_cm3 for t in self.config.tools])
            if self.config.tools
            else 1.24
        )
        # 1 cm^3 = 1000 mm^3
        total_purge_g = total_purge_mm3 * 1e-3 * avg_rho
        max_xy_um = max(
            (math.hypot(s.dock_error_x_um, s.dock_error_y_um) for s in self.swaps),
            default=0.0,
        )
        max_z_um = max((abs(s.dock_error_z_um) for s in self.swaps), default=0.0)
        return MultiToolReport(
            system_type=self.config.system_type,
            final_state=self.state,
            active_tool=self.active_tool,
            swap_count=len(self.swaps),
            total_swap_time_s=total_swap_s,
            total_purge_volume_mm3=total_purge_mm3,
            total_purge_mass_g=total_purge_g,
            total_ooze_volume_mm3=total_ooze_mm3,
            max_dock_error_xy_um=max_xy_um,
            max_dock_error_z_um=max_z_um,
            runout_events=self.runout_events,
            tangle_events=self.tangle_events,
            fault_recovery_time_s=self.fault_recovery_time_s,
            aborted=self.aborted,
            state_trace=list(self.state_trace),
            swaps=list(self.swaps),
        )


# ---------------------------------------------------------------------------
# 4. Architecture-Specific Configs & Plant3DParams Hydration
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DeltaConfig3D:
    """Delta robot geometry & tower actuator limits."""

    delta_radius_mm: float = 135.0
    delta_arm_length_mm: float = 280.0
    build_radius_mm: float = 130.0
    carriage_mass_g: float = 65.0
    effector_mass_g: float = 180.0
    tower_max_vel_mm_s: float = 600.0
    tower_max_accel_mm_s2: float = 25000.0
    tower_stiffness_n_per_m: float = 2.8e5


@dataclasses.dataclass
class IdexConfig3D:
    """IDEX dual-X-carriage geometry, mode, and collision constraints."""

    mode: IdexMode = "primary"
    t0_park_x_mm: float = -35.0
    t1_park_x_mm: float = 335.0
    min_carriage_separation_mm: float = 38.0
    t0_mass_g: float = 290.0
    t1_mass_g: float = 290.0
    copy_offset_x_mm: float = 150.0
    mirror_plane_x_mm: float = 150.0


@dataclasses.dataclass
class Plant3DParams:
    """Complete 3D multi-architecture physical plant parameters hydrated from ``PrinterSpec``."""

    name: str
    architecture: Architecture3D = "corexy"
    base_plant: PlantParams = dataclasses.field(default_factory=lambda: PlantParams(name="default"))
    stepper: StepperDriveParams = dataclasses.field(default_factory=StepperDriveParams)
    z_drive: ZDriveConfig3D = dataclasses.field(default_factory=ZDriveConfig3D)
    bed_mesh: BedMeshSurface3D = dataclasses.field(default_factory=BedMeshSurface3D.flat)
    delta: DeltaConfig3D = dataclasses.field(default_factory=DeltaConfig3D)
    idex: IdexConfig3D = dataclasses.field(default_factory=IdexConfig3D)
    multi_tool: MultiToolConfig = dataclasses.field(default_factory=MultiToolConfig)
    build_volume_mm: tuple[float, float, float] = (300.0, 300.0, 300.0)
    filament_density_g_cm3: float = 1.24
    initial_part_mass_g: float = 0.0
    # Optional reference PrinterSpec (for exact Delta kinematics from kinematics.solvers)
    source_spec: PrinterSpec | None = None

    @classmethod
    def from_printer_spec(
        cls,
        spec: PrinterSpec,
        *,
        include_bed_fea: bool = True,
        architecture_override: Architecture3D | None = None,
        idex_config: IdexConfig3D | None = None,
        multi_tool_config: MultiToolConfig | None = None,
    ) -> "Plant3DParams":
        """Hydrate full 3D plant parameters from any PrintSim ``PrinterSpec``."""
        base = PlantParams.from_printer_spec(spec)
        stepper = StepperDriveParams.from_printer_spec(spec)
        bed_fea = solve_bed_plate_fem(spec) if include_bed_fea else None
        z_cfg = ZDriveConfig3D.from_printer_spec(spec, bed_fea=bed_fea)
        bx_mm, by_mm, bz_mm = (float(v) for v in spec.kinematics.build_volume_mm)
        bed_mesh = (
            BedMeshSurface3D.from_bed_plate_fea(spec, bed_fea=bed_fea)
            if bed_fea is not None
            else BedMeshSurface3D.flat(bx_mm, by_mm)
        )

        arch: Architecture3D
        if architecture_override is not None:
            arch = architecture_override
        else:
            raw_arch = str(spec.architecture).lower()
            if raw_arch in ("corexy", "box_cartesian", "cartesian_bedslinger", "delta"):
                arch = raw_arch  # type: ignore[assignment]
            else:
                arch = "corexy"

        if arch == "corexz":
            z_cfg.z_architecture = "corexz_belted"
            z_cfg.z_lead_mm = float(base.rotation_distance_mm)
            z_cfg.z_wobble_xy_amp_um = 0.4
            z_cfg.z_wobble_z_amp_um = 0.4
            z_cfg.z_backlash_um = 2.0

        # Ensure bedslinger / corexz Y mass includes heated bed mass
        if arch in ("cartesian_bedslinger", "corexz"):
            bed_mass_kg = float(spec.bed.mass_g) * 1e-3
            if base.m_y_kg < bed_mass_kg:
                base.m_y_kg = bed_mass_kg

        delta_cfg = DeltaConfig3D(
            delta_radius_mm=float(getattr(spec.kinematics, "delta_radius_mm", 135.0)),
            delta_arm_length_mm=float(getattr(spec.kinematics, "delta_arm_length_mm", 280.0)),
            build_radius_mm=0.5 * min(bx_mm, by_mm),
            effector_mass_g=max(80.0, float(base.m_x_kg) * 1000.0),
            tower_max_vel_mm_s=max(float(spec.kinematics.max_velocity_mm_s) * 1.4, 400.0),
            tower_max_accel_mm_s2=max(float(spec.kinematics.max_accel_mm_s2) * 1.6, 12000.0),
        )

        idex_cfg = idex_config or IdexConfig3D(
            mode="primary",
            t0_park_x_mm=-35.0,
            t1_park_x_mm=bx_mm + 35.0,
            min_carriage_separation_mm=min(38.0, 0.20 * bx_mm),
            t0_mass_g=max(120.0, float(base.m_x_kg) * 1000.0),
            t1_mass_g=max(120.0, float(base.m_x_kg) * 1000.0),
            copy_offset_x_mm=0.5 * bx_mm,
            mirror_plane_x_mm=0.5 * bx_mm,
        )

        if multi_tool_config is not None:
            mt_cfg = multi_tool_config
        elif arch == "toolchanger":
            mt_cfg = MultiToolConfig.preset("toolchanger", num_tools=4)
        elif arch == "idex":
            mt_cfg = MultiToolConfig.preset("idex", num_tools=2)
        else:
            mt_cfg = MultiToolConfig.preset("single", num_tools=1)

        return cls(
            name=str(spec.name),
            architecture=arch,
            base_plant=base,
            stepper=stepper,
            z_drive=z_cfg,
            bed_mesh=bed_mesh,
            delta=delta_cfg,
            idex=idex_cfg,
            multi_tool=mt_cfg,
            build_volume_mm=(bx_mm, by_mm, bz_mm),
            source_spec=spec,
        )


# ---------------------------------------------------------------------------
# 5. 3D Trajectory Container & Multi-Architecture Coupled Plant Solver
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Trajectory3D:
    """Sampled 3D + Extruder + Multi-Tool / IDEX trajectory for SIL plant evaluation."""

    name: str
    t_s: np.ndarray
    x_mm: np.ndarray
    y_mm: np.ndarray
    z_mm: np.ndarray
    e_mm: np.ndarray
    tool_index: np.ndarray | None = None
    x2_mm: np.ndarray | None = None  # IDEX secondary X carriage (T1)
    idex_mode: IdexMode = "primary"
    feature_tags: tuple[str, ...] | None = None
    reference_xyz_mm: np.ndarray | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        if len(self.t_s) < 2:
            return 0.0
        return float(self.t_s[-1] - self.t_s[0])

    @classmethod
    def from_planner_trajectory(
        cls,
        traj: PlannerTrajectory,
        *,
        z_mm: float | np.ndarray = 0.2,
        tool_index: np.ndarray | None = None,
        idex_mode: IdexMode = "primary",
    ) -> "Trajectory3D":
        n = len(traj.t_s)
        if np.ndim(z_mm) == 0:
            z_arr = np.full(n, float(z_mm), dtype=float)
        else:
            z_arr = np.asarray(z_mm, dtype=float)
        e_arr = (
            np.asarray(traj.e_mm, dtype=float)
            if traj.e_mm is not None
            else np.zeros(n, dtype=float)
        )
        ref_xyz = None
        if traj.reference_xy_mm is not None and len(traj.reference_xy_mm) > 0:
            z_ref = float(z_arr[0]) if n > 0 else 0.2
            ref_xyz = np.column_stack(
                [traj.reference_xy_mm[:, 0], traj.reference_xy_mm[:, 1], np.full(len(traj.reference_xy_mm), z_ref)]
            )
        return cls(
            name=traj.name,
            t_s=np.asarray(traj.t_s, dtype=float),
            x_mm=np.asarray(traj.x_mm, dtype=float),
            y_mm=np.asarray(traj.y_mm, dtype=float),
            z_mm=z_arr,
            e_mm=e_arr,
            tool_index=tool_index,
            idex_mode=idex_mode,
            reference_xyz_mm=ref_xyz,
            metadata=dict(traj.metadata),
        )

    def to_planner_trajectory_2d(self) -> PlannerTrajectory:
        """Project to 2D+E ``PlannerTrajectory`` for compatibility with ``serval_bench``."""
        t = np.asarray(self.t_s, dtype=float)
        x = np.asarray(self.x_mm, dtype=float)
        y = np.asarray(self.y_mm, dtype=float)
        if len(t) >= 3:
            vx = np.gradient(x, t, edge_order=2)
            vy = np.gradient(y, t, edge_order=2)
            ax = np.gradient(vx, t, edge_order=2)
            ay = np.gradient(vy, t, edge_order=2)
        elif len(t) == 2:
            dt = max(float(t[1] - t[0]), 1e-9)
            vx = np.full(2, (x[1] - x[0]) / dt)
            vy = np.full(2, (y[1] - y[0]) / dt)
            ax = np.zeros(2)
            ay = np.zeros(2)
        else:
            vx = np.zeros_like(x)
            vy = np.zeros_like(y)
            ax = np.zeros_like(x)
            ay = np.zeros_like(y)
        ref_xy = (
            self.reference_xyz_mm[:, :2].copy()
            if self.reference_xyz_mm is not None and len(self.reference_xyz_mm) > 0
            else None
        )
        return PlannerTrajectory(
            name=self.name,
            t_s=t,
            x_mm=x,
            y_mm=y,
            e_mm=np.asarray(self.e_mm, dtype=float),
            vx_mm_s=vx,
            vy_mm_s=vy,
            ax_mm_s2=ax,
            ay_mm_s2=ay,
            reference_xy_mm=ref_xy,
            metadata=dict(self.metadata),
        )


@dataclasses.dataclass
class Sim3DResult:
    """Telemetry arrays and unit-suffixed KPIs from ``simulate_3d_plant``."""

    printer_name: str
    architecture: str
    trajectory_name: str
    t_s: np.ndarray
    x_load_mm: np.ndarray
    y_load_mm: np.ndarray
    z_load_mm: np.ndarray
    x2_load_mm: np.ndarray | None
    x_err_um: np.ndarray
    y_err_um: np.ndarray
    z_err_um: np.ndarray
    f_x_trace_hz: np.ndarray
    f_y_trace_hz: np.ndarray
    part_mass_trace_g: np.ndarray
    duration_s: float
    rms_xy_err_um: float
    max_xy_err_um: float
    rms_z_err_um: float
    max_z_err_um: float
    max_z_wobble_xy_um: float
    first_layer_z_err_rms_um: float
    part_mass_final_g: float
    f_x_start_hz: float
    f_x_end_hz: float
    f_y_start_hz: float
    f_y_end_hz: float
    motor_saturation_pct: float
    missed_step_detected: bool
    # Delta-specific diagnostics
    delta_workspace_ok: bool = True
    delta_max_tower_vel_mm_s: float = 0.0
    delta_max_tower_accel_mm_s2: float = 0.0
    delta_tower_limit_exceeded: bool = False
    # CoreXZ gravity bias diagnostic
    corexz_gravity_torque_nm: float = 0.0
    # IDEX diagnostics
    idex_mode: str = "primary"
    idex_min_clearance_mm: float | None = None
    idex_collision_detected: bool = False
    # Toolchanger / MMU / INDX report
    multi_tool_report: MultiToolReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "architecture": self.architecture,
            "trajectory_name": self.trajectory_name,
            "duration_s": round(self.duration_s, 4),
            "rms_xy_err_um": round(self.rms_xy_err_um, 3),
            "max_xy_err_um": round(self.max_xy_err_um, 3),
            "rms_z_err_um": round(self.rms_z_err_um, 3),
            "max_z_err_um": round(self.max_z_err_um, 3),
            "max_z_wobble_xy_um": round(self.max_z_wobble_xy_um, 3),
            "first_layer_z_err_rms_um": round(self.first_layer_z_err_rms_um, 3),
            "part_mass_final_g": round(self.part_mass_final_g, 3),
            "f_x_start_hz": round(self.f_x_start_hz, 2),
            "f_x_end_hz": round(self.f_x_end_hz, 2),
            "f_y_start_hz": round(self.f_y_start_hz, 2),
            "f_y_end_hz": round(self.f_y_end_hz, 2),
            "motor_saturation_pct": round(self.motor_saturation_pct, 3),
            "missed_step_detected": bool(self.missed_step_detected),
            "delta_workspace_ok": bool(self.delta_workspace_ok),
            "delta_max_tower_vel_mm_s": round(self.delta_max_tower_vel_mm_s, 2),
            "delta_max_tower_accel_mm_s2": round(self.delta_max_tower_accel_mm_s2, 1),
            "delta_tower_limit_exceeded": bool(self.delta_tower_limit_exceeded),
            "corexz_gravity_torque_nm": round(self.corexz_gravity_torque_nm, 4),
            "idex_mode": self.idex_mode,
            "idex_min_clearance_mm": (
                round(self.idex_min_clearance_mm, 3)
                if self.idex_min_clearance_mm is not None
                else None
            ),
            "idex_collision_detected": bool(self.idex_collision_detected),
            "multi_tool": (
                self.multi_tool_report.to_dict() if self.multi_tool_report is not None else None
            ),
        }


def _delta_kinematics_sample(
    params: Plant3DParams, x_mm: float, y_mm: float, z_mm: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute Delta tower positions (m) and 3x3 Jacobian at ``(x_mm, y_mm, z_mm)``."""
    bx_mm, by_mm, _ = params.build_volume_mm
    cx_mm = x_mm - 0.5 * bx_mm
    cy_mm = y_mm - 0.5 * by_mm

    if params.source_spec is not None and str(params.source_spec.architecture).lower() == "delta":
        try:
            a, b, c = inverse_kinematics(params.source_spec, (x_mm, y_mm, z_mm))
            j_mat = _delta_jacobian(params.source_spec, cx_mm * 1e-3, cy_mm * 1e-3)
            # Round-trip check with forward_kinematics stays exact; workspace valid
            return np.array([a, b, c], dtype=float) * 1e-3, j_mat, True
        except ValueError:
            return np.zeros(3, dtype=float), np.eye(3, dtype=float), False

    r_mm = float(params.delta.delta_radius_mm)
    arm_mm = float(params.delta.delta_arm_length_mm)
    angles = (math.radians(90.0), math.radians(210.0), math.radians(330.0))
    towers_m = np.array([[r_mm * math.cos(a), r_mm * math.sin(a)] for a in angles], dtype=float) * 1e-3
    arm_m = arm_mm * 1e-3
    cx_m = cx_mm * 1e-3
    cy_m = cy_mm * 1e-3
    z_m = z_mm * 1e-3

    t_pos = np.zeros(3, dtype=float)
    j_rows = np.zeros((3, 3), dtype=float)
    for idx, (tx, ty) in enumerate(towers_m):
        dx = cx_m - float(tx)
        dy = cy_m - float(ty)
        rem = arm_m * arm_m - dx * dx - dy * dy
        if rem <= 1e-7:
            return np.zeros(3, dtype=float), np.eye(3, dtype=float), False
        h_i = math.sqrt(rem)
        t_pos[idx] = z_m + h_i
        j_rows[idx, 0] = -dx / h_i
        j_rows[idx, 1] = -dy / h_i
        j_rows[idx, 2] = 1.0
    return t_pos, j_rows, True


def _integrate_kelvin_voigt_axis(
    pos_cmd_m: float,
    vel_cmd_m_s: float,
    x_load_m: float,
    v_load_m_s: float,
    m_kg: float,
    omega_n_rad_s: float,
    zeta: float,
    f_fric_n: float,
    f_ext_n: float,
    dt_s: float,
    v0_m_s: float = 0.005,
    *,
    pos_cmd_prev_m: float | None = None,
    vel_cmd_prev_m_s: float | None = None,
) -> tuple[float, float, float]:
    """Sub-stepped semi-implicit Euler integration of a single Kelvin-Voigt axis (SI).

    Linearly interpolates the motor reference ``(pos_cmd, vel_cmd)`` across the
    interval ``[t_{i-1}, t_i]`` when previous-step values are supplied, preventing
    a discrete zero-order-hold ``+0.5 * v * dt`` numerical phase-lead bias.

    Returns ``(new_x_m, new_v_m_s, spring_force_n)``.
    """
    k_n_m = m_kg * omega_n_rad_s * omega_n_rad_s
    c_ns_m = 2.0 * zeta * m_kg * omega_n_rad_s
    # Stability criterion: omega_n * dt_sub <= 0.25
    n_sub = max(1, int(math.ceil(omega_n_rad_s * dt_s / 0.22)))
    dt_sub = dt_s / float(n_sub)
    p0 = pos_cmd_m if pos_cmd_prev_m is None else pos_cmd_prev_m
    v0_cmd = vel_cmd_m_s if vel_cmd_prev_m_s is None else vel_cmd_prev_m_s
    dp = pos_cmd_m - p0
    dv_cmd = vel_cmd_m_s - v0_cmd
    inv_n_sub = 1.0 / float(n_sub)
    x = x_load_m
    v = v_load_m_s
    f_spring = 0.0
    for s in range(n_sub):
        frac = float(s) * inv_n_sub
        p_ref = p0 + frac * dp
        v_ref = v0_cmd + frac * dv_cmd
        f_spring = k_n_m * (p_ref - x) + c_ns_m * (v_ref - v)
        f_coul = f_fric_n * math.tanh(v / max(v0_m_s, 1e-4))
        a = (f_spring - f_coul + f_ext_n) / max(m_kg, 1e-6)
        v += a * dt_sub
        x += v * dt_sub
    return x, v, f_spring


def _resolve_idex_x2_mm(
    params: Plant3DParams,
    traj: Trajectory3D,
    mode: IdexMode,
) -> np.ndarray:
    """Resolve secondary IDEX X carriage (T1) command profile (mm)."""
    if traj.x2_mm is not None and len(traj.x2_mm) == len(traj.x_mm):
        return np.asarray(traj.x2_mm, dtype=float)
    x1 = np.asarray(traj.x_mm, dtype=float)
    if mode == "copy":
        return x1 + float(params.idex.copy_offset_x_mm)
    if mode == "mirror":
        return 2.0 * float(params.idex.mirror_plane_x_mm) - x1
    # Primary mode: park T1 safely unless tool_index selects T1
    if traj.tool_index is not None and len(traj.tool_index) == len(x1):
        t_idx = np.asarray(traj.tool_index, dtype=int)
        return np.where(t_idx == 1, x1, float(params.idex.t1_park_x_mm))
    return np.full_like(x1, float(params.idex.t1_park_x_mm))


def simulate_3d_plant(
    params: Plant3DParams,
    traj: Trajectory3D,
    *,
    seed: int = 42,
) -> Sim3DResult:
    """Simulate a 3D trajectory on any supported PrintSim printer architecture (strict SI).

    Couples:
    - Architecture kinematics & actuator torque/velocity saturation
    - Spatial & Z-height modal frequency evolution
    - Live printed part-mass accumulation on moving-bed architectures
    - Bed-mesh Z-compensation tracking, QGL/Z-tilt residual plane tilt, Z-leadscrew
      periodic wobble, and axial Z reversal backlash
    - Multi-tool / MMU / INDX / IDEX state machine & dynamic toolhead mass updates
    """
    t_s = np.asarray(traj.t_s, dtype=float)
    n = len(t_s)
    if n < 2:
        raise ValueError("Trajectory3D must contain at least 2 samples")

    x_cmd_mm = np.asarray(traj.x_mm, dtype=float)
    y_cmd_mm = np.asarray(traj.y_mm, dtype=float)
    z_cmd_mm = np.asarray(traj.z_mm, dtype=float)
    e_cmd_mm = np.asarray(traj.e_mm, dtype=float)
    tool_arr = (
        np.asarray(traj.tool_index, dtype=int)
        if traj.tool_index is not None and len(traj.tool_index) == n
        else np.zeros(n, dtype=int)
    )

    arch = params.architecture
    base = params.base_plant
    z_cfg = params.z_drive
    bx_mm, by_mm, bz_mm = params.build_volume_mm

    # Precompute commanded derivatives (SI: m/s, m/s^2)
    x_cmd_m = x_cmd_mm * 1e-3
    y_cmd_m = y_cmd_mm * 1e-3
    z_cmd_m = z_cmd_mm * 1e-3
    vx_cmd_m_s = np.gradient(x_cmd_m, t_s, edge_order=2 if n >= 3 else 1)
    vy_cmd_m_s = np.gradient(y_cmd_m, t_s, edge_order=2 if n >= 3 else 1)
    vz_cmd_m_s = np.gradient(z_cmd_m, t_s, edge_order=2 if n >= 3 else 1)
    ax_cmd_m_s2 = np.gradient(vx_cmd_m_s, t_s, edge_order=2 if n >= 3 else 1)
    ay_cmd_m_s2 = np.gradient(vy_cmd_m_s, t_s, edge_order=2 if n >= 3 else 1)
    az_cmd_m_s2 = np.gradient(vz_cmd_m_s, t_s, edge_order=2 if n >= 3 else 1)

    # Bed-mesh true surface vs firmware compensation (um -> m)
    true_bed_um = params.bed_mesh.sample_true_surface_um(x_cmd_mm, y_cmd_mm)
    mesh_comp_um = params.bed_mesh.sample_mesh_compensation_um(x_cmd_mm, y_cmd_mm, z_cmd_mm)
    # Residual plane tilt from QGL / Z_TILT relative to bed center
    tilt_um = (
        z_cfg.residual_roll_mrad * (x_cmd_mm - 0.5 * bx_mm)
        + z_cfg.residual_pitch_mrad * (y_cmd_mm - 0.5 * by_mm)
    )
    # Commanded Z with bed-mesh compensation applied by firmware
    z_fw_cmd_m = z_cmd_m + mesh_comp_um * 1e-6

    # Live printed part-mass accumulation from positive extrusion increments (retraction-debt aware)
    part_mass_kg = np.zeros(n, dtype=float)
    cur_part_kg = max(float(params.initial_part_mass_g), 0.0) * 1e-3
    retract_debt_mm = 0.0
    # g/mm of 1.75mm filament -> kg/mm
    kg_per_mm_e = (_FILAMENT_AREA_MM2 * 1e-3 * float(params.filament_density_g_cm3)) * 1e-3
    part_mass_kg[0] = cur_part_kg
    for i in range(1, n):
        de = float(e_cmd_mm[i] - e_cmd_mm[i - 1])
        if de < 0.0:
            retract_debt_mm += -de
        elif de > 0.0:
            if retract_debt_mm > 0.0:
                pay = min(de, retract_debt_mm)
                retract_debt_mm -= pay
                de -= pay
            if de > 0.0:
                cur_part_kg += de * kg_per_mm_e
        part_mass_kg[i] = cur_part_kg

    # Initialize Multi-Tool / MMU / INDX state machine
    mt_sm = MultiToolStateMachine(params.multi_tool, seed=seed)
    mt_sm.start_print()

    # IDEX carriage resolution
    idex_mode: IdexMode = traj.idex_mode if arch == "idex" else "primary"
    x2_cmd_mm = _resolve_idex_x2_mm(params, traj, idex_mode) if arch == "idex" else None
    x2_cmd_m = x2_cmd_mm * 1e-3 if x2_cmd_mm is not None else None
    vx2_cmd_m_s = (
        np.gradient(x2_cmd_m, t_s, edge_order=2 if n >= 3 else 1) if x2_cmd_m is not None else None
    )

    # Output arrays
    x_load_m = np.zeros(n, dtype=float)
    y_load_m = np.zeros(n, dtype=float)
    z_load_m = np.zeros(n, dtype=float)
    x2_load_m = np.zeros(n, dtype=float) if arch == "idex" else None
    f_x_trace_hz = np.zeros(n, dtype=float)
    f_y_trace_hz = np.zeros(n, dtype=float)
    z_wobble_xy_mag_um = np.zeros(n, dtype=float)

    x_load_m[0] = x_cmd_m[0]
    y_load_m[0] = y_cmd_m[0]
    z_load_m[0] = z_fw_cmd_m[0]
    if x2_load_m is not None and x2_cmd_m is not None:
        x2_load_m[0] = x2_cmd_m[0]

    vx_l = float(vx_cmd_m_s[0])
    vy_l = float(vy_cmd_m_s[0])
    vz_l = float(vz_cmd_m_s[0])
    vx2_l = float(vx2_cmd_m_s[0]) if vx2_cmd_m_s is not None else 0.0

    # Z-backlash state (m)
    z_backlash_m = max(float(z_cfg.z_backlash_um), 0.0) * 1e-6
    z_lash_pos_m = 0.0  # signed offset in [-z_backlash_m/2, +z_backlash_m/2]
    z_prev_cmd_m = float(z_fw_cmd_m[0])
    x_eff_prev_m = float(x_cmd_m[0])
    y_eff_prev_m = float(y_cmd_m[0])
    z_eff_prev_m = float(z_fw_cmd_m[0])
    x2_eff_prev_m = float(x2_cmd_m[0]) if x2_cmd_m is not None else 0.0

    # Actuator & architecture diagnostics
    r_p_m = max(float(base.pulley_radius_m), 1e-4)
    motors_per_belt = max(int(base.motors_per_belt), 1)
    sat_steps = 0
    missed_step = False
    delta_ok = True
    delta_max_v_m_s = 0.0
    delta_max_a_m_s2 = 0.0
    delta_limit_hit = False
    prev_delta_v_tower = np.zeros(3, dtype=float)
    corexz_grav_tau_nm = 0.0
    idex_min_clear_mm: float | None = None
    idex_collision = False

    # Nominal base toolhead mass for dynamic toolchanger scaling
    base_tool_mass_kg = max(float(base.m_x_kg), 0.05)
    m_x_nom_kg = base_tool_mass_kg
    m_y_nom_kg = max(float(base.m_y_kg), 0.15)
    if arch == "idex":
        # Both X carriages ride on the Y gantry
        m_x_nom_kg = max(0.08, params.idex.t0_mass_g * 1e-3)
        m_y_nom_kg = max(m_y_nom_kg, (params.idex.t0_mass_g + params.idex.t1_mass_g) * 1e-3 + 0.35)

    # Pre-check initial Delta kinematics
    if arch == "delta":
        _, j0, ok0 = _delta_kinematics_sample(params, float(x_cmd_mm[0]), float(y_cmd_mm[0]), float(z_cmd_mm[0]))
        if not ok0:
            delta_ok = False
        else:
            prev_delta_v_tower = j0 @ np.array([vx_cmd_m_s[0], vy_cmd_m_s[0], vz_cmd_m_s[0]])

    for i in range(n):
        ti = float(t_s[i])
        dt = float(t_s[i] - t_s[i - 1]) if i > 0 else float(t_s[1] - t_s[0])
        dt = max(dt, 1e-6)

        # 1. Multi-tool swaps & runout/tangle faults
        target_t = int(tool_arr[i])
        if target_t != mt_sm.active_tool:
            mt_sm.execute_tool_change(target_t, ti)
        mt_sm.check_and_handle_faults(ti)
        dock_ex_m, dock_ey_m, dock_ez_m = (v * 1e-6 for v in mt_sm.current_dock_error_um())

        # Active toolhead mass (changes dynamically on toolchanger swaps)
        if params.multi_tool.system_type in ("toolchanger", "indx"):
            cur_tool_kg = max(0.05, mt_sm.get_tool(mt_sm.active_tool).mass_g * 1e-3)
            m_x_eff = cur_tool_kg
        else:
            m_x_eff = m_x_nom_kg

        # 2. Moving-bed live part-mass accumulation
        if arch in ("cartesian_bedslinger", "corexz"):
            m_y_eff = m_y_nom_kg + float(part_mass_kg[i])
        else:
            m_y_eff = m_y_nom_kg

        # 3. Local spatial & Z-height modal frequencies
        fx_spatial = base.sample_spatial_freq_hz(float(x_cmd_mm[i]), float(y_cmd_mm[i]), "x")
        fy_spatial = base.sample_spatial_freq_hz(float(x_cmd_mm[i]), float(y_cmd_mm[i]), "y")
        zx_scale = z_cfg.freq_scale_at_z(float(z_cmd_mm[i]), bz_mm, "x")
        zy_scale = z_cfg.freq_scale_at_z(float(z_cmd_mm[i]), bz_mm, "y")

        # Mass shift scaling f ~ sqrt(m_nom / m_eff)
        fx_local = fx_spatial * zx_scale * math.sqrt(m_x_nom_kg / max(m_x_eff, 1e-4))
        fy_local = fy_spatial * zy_scale * math.sqrt(m_y_nom_kg / max(m_y_eff, 1e-4))

        if arch == "delta":
            t_pos_m, j_mat, ok = _delta_kinematics_sample(
                params, float(x_cmd_mm[i]), float(y_cmd_mm[i]), float(z_cmd_mm[i])
            )
            if not ok:
                delta_ok = False
                j_mat = np.eye(3, dtype=float)
            # Jacobian-projected XY stiffness K_eff = J^T * K_tower * J
            k_eff = float(params.delta.tower_stiffness_n_per_m) * (j_mat.T @ j_mat)
            m_eff_kg = max(0.06, float(params.delta.effector_mass_g) * 1e-3)
            fx_delta = math.sqrt(max(float(k_eff[0, 0]) / m_eff_kg, 1.0)) / (2.0 * math.pi)
            fy_delta = math.sqrt(max(float(k_eff[1, 1]) / m_eff_kg, 1.0)) / (2.0 * math.pi)
            fx_local = fx_delta * zx_scale
            fy_local = fy_delta * zy_scale

            # Tower velocities & accelerations
            v_cart = np.array([vx_cmd_m_s[i], vy_cmd_m_s[i], vz_cmd_m_s[i]], dtype=float)
            v_tower = j_mat @ v_cart
            a_tower = (v_tower - prev_delta_v_tower) / dt if i > 0 else np.zeros(3)
            prev_delta_v_tower = v_tower
            max_v = float(np.max(np.abs(v_tower)))
            max_a = float(np.max(np.abs(a_tower)))
            delta_max_v_m_s = max(delta_max_v_m_s, max_v)
            delta_max_a_m_s2 = max(delta_max_a_m_s2, max_a)
            if (
                max_v * 1000.0 > params.delta.tower_max_vel_mm_s
                or max_a * 1000.0 > params.delta.tower_max_accel_mm_s2
            ):
                delta_limit_hit = True

        f_x_trace_hz[i] = fx_local
        f_y_trace_hz[i] = fy_local

        if i == 0:
            continue

        # 4. Z-leadscrew periodic wobble & axial backlash
        lead_m = max(float(z_cfg.z_lead_mm) * 1e-3, 1e-4)
        z_phase = 2.0 * math.pi * (float(z_fw_cmd_m[i]) / lead_m)
        wobble_x_m = (float(z_cfg.z_wobble_xy_amp_um) * 1e-6) * math.sin(z_phase)
        wobble_y_m = (float(z_cfg.z_wobble_xy_amp_um) * 1e-6) * math.cos(z_phase)
        wobble_z_m = (float(z_cfg.z_wobble_z_amp_um) * 1e-6) * math.sin(z_phase)
        z_wobble_xy_mag_um[i] = math.hypot(wobble_x_m, wobble_y_m) * 1e6

        dz_cmd = float(z_fw_cmd_m[i] - z_prev_cmd_m)
        z_prev_cmd_m = float(z_fw_cmd_m[i])
        if z_backlash_m > 0.0 and abs(dz_cmd) > 1e-12:
            # Hysteretic deadband: actuator must traverse z_backlash_m on direction reversal
            half_l = 0.5 * z_backlash_m
            z_lash_pos_m = min(max(z_lash_pos_m + dz_cmd, -half_l), half_l)
        z_eff_cmd_m = float(z_fw_cmd_m[i]) - z_lash_pos_m + wobble_z_m + dock_ez_m

        # 5. Integrate X, Y, Z coupled structural dynamics in SI
        wx = 2.0 * math.pi * max(fx_local, 5.0)
        wy = 2.0 * math.pi * max(fy_local, 5.0)
        wz = math.sqrt(max(z_cfg.z_stiffness_n_per_m / max(z_cfg.z_moving_mass_kg, 0.1), 100.0))

        # CoreXZ gravity bias on coupled X/Z belts
        f_ext_z = 0.0
        if arch == "corexz":
            m_xz_kg = m_x_eff + 0.55  # X beam + toolhead supported by A/B belts
            f_grav_n = m_xz_kg * _GRAVITY_M_S2
            # Split equally across A & B motors (each carries 0.5 * m_xz * g * r_p)
            corexz_grav_tau_nm = 0.5 * f_grav_n * r_p_m
            f_ext_z = -0.02 * f_grav_n  # residual uncompensated belt creep load

        x_eff_cmd_m = float(x_cmd_m[i]) + wobble_x_m + dock_ex_m
        y_eff_cmd_m = float(y_cmd_m[i]) + wobble_y_m + dock_ey_m
        x_next, vx_l, fx_spring = _integrate_kelvin_voigt_axis(
            x_eff_cmd_m,
            float(vx_cmd_m_s[i]),
            float(x_load_m[i - 1]),
            vx_l,
            m_x_eff,
            wx,
            float(base.zeta_x),
            float(base.rail_friction_n) * 0.5,
            0.0,
            dt,
            pos_cmd_prev_m=x_eff_prev_m,
            vel_cmd_prev_m_s=float(vx_cmd_m_s[i - 1]),
        )
        y_next, vy_l, fy_spring = _integrate_kelvin_voigt_axis(
            y_eff_cmd_m,
            float(vy_cmd_m_s[i]),
            float(y_load_m[i - 1]),
            vy_l,
            m_y_eff,
            wy,
            float(base.zeta_y),
            float(base.rail_friction_n),
            0.0,
            dt,
            pos_cmd_prev_m=y_eff_prev_m,
            vel_cmd_prev_m_s=float(vy_cmd_m_s[i - 1]),
        )
        z_next, vz_l, _fz_spring = _integrate_kelvin_voigt_axis(
            z_eff_cmd_m,
            float(vz_cmd_m_s[i]),
            float(z_load_m[i - 1]),
            vz_l,
            float(z_cfg.z_moving_mass_kg),
            wz,
            float(z_cfg.z_damping_ratio),
            1.5,
            f_ext_z,
            dt,
            pos_cmd_prev_m=z_eff_prev_m,
            vel_cmd_prev_m_s=float(vz_cmd_m_s[i - 1]),
        )
        x_eff_prev_m = x_eff_cmd_m
        y_eff_prev_m = y_eff_cmd_m
        z_eff_prev_m = z_eff_cmd_m

        x_load_m[i] = x_next
        y_load_m[i] = y_next
        z_load_m[i] = z_next

        # IDEX T1 secondary X carriage dynamics + collision check
        if arch == "idex" and x2_load_m is not None and x2_cmd_m is not None and vx2_cmd_m_s is not None:
            m_x2 = max(0.08, params.idex.t1_mass_g * 1e-3)
            fx2 = fx_local * math.sqrt(m_x_eff / m_x2)
            wx2 = 2.0 * math.pi * max(fx2, 5.0)
            x2_eff_cmd_m = float(x2_cmd_m[i]) + wobble_x_m
            x2_next, vx2_l, _ = _integrate_kelvin_voigt_axis(
                x2_eff_cmd_m,
                float(vx2_cmd_m_s[i]),
                float(x2_load_m[i - 1]),
                vx2_l,
                m_x2,
                wx2,
                float(base.zeta_x),
                float(base.rail_friction_n) * 0.5,
                0.0,
                dt,
                pos_cmd_prev_m=x2_eff_prev_m,
                vel_cmd_prev_m_s=float(vx2_cmd_m_s[i - 1]),
            )
            x2_eff_prev_m = x2_eff_cmd_m
            x2_load_m[i] = x2_next
            sep_mm = (x2_next - x_next) * 1000.0
            if idex_min_clear_mm is None or sep_mm < idex_min_clear_mm:
                idex_min_clear_mm = sep_mm
            if sep_mm < float(params.idex.min_carriage_separation_mm):
                idex_collision = True

        # 6. Motor torque / speed saturation & missed-step check
        if arch == "corexy":
            v_a = float(vx_cmd_m_s[i] + vy_cmd_m_s[i])
            v_b = float(vx_cmd_m_s[i] - vy_cmd_m_s[i])
            a_a = float(ax_cmd_m_s2[i] + ay_cmd_m_s2[i])
            a_b = float(ax_cmd_m_s2[i] - ay_cmd_m_s2[i])
            f_a = 0.5 * (fx_spring + fy_spring)
            f_b = 0.5 * (fx_spring - fy_spring)
            tau_req_a = abs(f_a * r_p_m / motors_per_belt + params.stepper.rotor_inertia_kg_m2 * (a_a / r_p_m))
            tau_req_b = abs(f_b * r_p_m / motors_per_belt + params.stepper.rotor_inertia_kg_m2 * (a_b / r_p_m))
            tau_av_a = params.stepper.available_torque_nm(v_a / r_p_m)
            tau_av_b = params.stepper.available_torque_nm(v_b / r_p_m)
            if tau_req_a > tau_av_a or tau_req_b > tau_av_b:
                sat_steps += 1
                if tau_req_a > 1.25 * max(tau_av_a, 1e-6) or tau_req_b > 1.25 * max(tau_av_b, 1e-6):
                    missed_step = True
        elif arch == "corexz":
            v_a = float(vx_cmd_m_s[i] + vz_cmd_m_s[i])
            v_b = float(vx_cmd_m_s[i] - vz_cmd_m_s[i])
            tau_req_a = abs(0.5 * fx_spring * r_p_m) + corexz_grav_tau_nm
            tau_req_b = abs(0.5 * fx_spring * r_p_m) + corexz_grav_tau_nm
            tau_av_a = params.stepper.available_torque_nm(v_a / r_p_m)
            tau_av_b = params.stepper.available_torque_nm(v_b / r_p_m)
            tau_req_y = abs(fy_spring * r_p_m)
            tau_av_y = params.stepper.available_torque_nm(float(vy_cmd_m_s[i]) / r_p_m)
            if tau_req_a > tau_av_a or tau_req_b > tau_av_b or tau_req_y > tau_av_y:
                sat_steps += 1
                if (
                    tau_req_a > 1.25 * max(tau_av_a, 1e-6)
                    or tau_req_y > 1.25 * max(tau_av_y, 1e-6)
                ):
                    missed_step = True
        else:
            tau_req_x = abs(fx_spring * r_p_m + params.stepper.rotor_inertia_kg_m2 * (float(ax_cmd_m_s2[i]) / r_p_m))
            tau_req_y = abs(fy_spring * r_p_m + params.stepper.rotor_inertia_kg_m2 * (float(ay_cmd_m_s2[i]) / r_p_m))
            tau_av_x = params.stepper.available_torque_nm(float(vx_cmd_m_s[i]) / r_p_m)
            tau_av_y = params.stepper.available_torque_nm(float(vy_cmd_m_s[i]) / r_p_m)
            if tau_req_x > tau_av_x or tau_req_y > tau_av_y:
                sat_steps += 1
                if tau_req_x > 1.25 * max(tau_av_x, 1e-6) or tau_req_y > 1.25 * max(tau_av_y, 1e-6):
                    missed_step = True

    # Convert telemetry to friendly suffixed units
    x_load_mm = x_load_m * 1000.0
    y_load_mm = y_load_m * 1000.0
    z_load_mm = z_load_m * 1000.0
    x2_load_mm = x2_load_m * 1000.0 if x2_load_m is not None else None

    x_err_um = (x_load_mm - x_cmd_mm) * 1000.0
    y_err_um = (y_load_mm - y_cmd_mm) * 1000.0
    # True nozzle-to-bed height error: actual nozzle Z minus (commanded layer Z + true bed surface + residual tilt)
    desired_nozzle_z_mm = z_cmd_mm + (true_bed_um + tilt_um) * 1e-3
    z_err_um = (z_load_mm - desired_nozzle_z_mm) * 1000.0

    xy_err_um = np.hypot(x_err_um, y_err_um)
    rms_xy_um = float(np.sqrt(np.mean(xy_err_um * xy_err_um)))
    max_xy_um = float(np.max(xy_err_um))
    rms_z_um = float(np.sqrt(np.mean(z_err_um * z_err_um)))
    max_z_um = float(np.max(np.abs(z_err_um)))

    # First-layer Z error (samples within lowest Z + 0.35 mm)
    z_floor = float(np.min(z_cmd_mm))
    fl_mask = z_cmd_mm <= (z_floor + 0.35)
    fl_z_rms_um = (
        float(np.sqrt(np.mean(z_err_um[fl_mask] ** 2))) if np.any(fl_mask) else rms_z_um
    )

    part_mass_g = part_mass_kg * 1000.0
    mt_report = mt_sm.build_report()

    return Sim3DResult(
        printer_name=params.name,
        architecture=arch,
        trajectory_name=traj.name,
        t_s=t_s,
        x_load_mm=x_load_mm,
        y_load_mm=y_load_mm,
        z_load_mm=z_load_mm,
        x2_load_mm=x2_load_mm,
        x_err_um=x_err_um,
        y_err_um=y_err_um,
        z_err_um=z_err_um,
        f_x_trace_hz=f_x_trace_hz,
        f_y_trace_hz=f_y_trace_hz,
        part_mass_trace_g=part_mass_g,
        duration_s=float(t_s[-1] - t_s[0]),
        rms_xy_err_um=rms_xy_um,
        max_xy_err_um=max_xy_um,
        rms_z_err_um=rms_z_um,
        max_z_err_um=max_z_um,
        max_z_wobble_xy_um=float(np.max(z_wobble_xy_mag_um)),
        first_layer_z_err_rms_um=fl_z_rms_um,
        part_mass_final_g=float(part_mass_g[-1]),
        f_x_start_hz=float(f_x_trace_hz[0]),
        f_x_end_hz=float(f_x_trace_hz[-1]),
        f_y_start_hz=float(f_y_trace_hz[0]),
        f_y_end_hz=float(f_y_trace_hz[-1]),
        motor_saturation_pct=100.0 * float(sat_steps) / max(n - 1, 1),
        missed_step_detected=bool(missed_step or delta_limit_hit),
        delta_workspace_ok=bool(delta_ok),
        delta_max_tower_vel_mm_s=float(delta_max_v_m_s * 1000.0),
        delta_max_tower_accel_mm_s2=float(delta_max_a_m_s2 * 1000.0),
        delta_tower_limit_exceeded=bool(delta_limit_hit),
        corexz_gravity_torque_nm=float(corexz_grav_tau_nm),
        idex_mode=idex_mode,
        idex_min_clearance_mm=idex_min_clear_mm,
        idex_collision_detected=bool(idex_collision),
        multi_tool_report=mt_report,
    )

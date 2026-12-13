"""3D Deposited-Bead Geometry Engine & Automated Virtual Metrology Scorecard.

Closes the "software/firmware change -> visual & dimensional printed part" gap
by sweeping variable-width/height 3D extruded beads along simulated nozzle
trajectories ``(x(t), y(t), z(t))`` coupled to:

1. **Viscoelastic Melt-Flow & Pressure Advance ODE (strict SI inside solver):**
   Axial filament compliance + shear-thinning power-law melt rheology +
   melt-chamber relaxation lag + extruder acceleration saturation to compute
   actual volumetric flow ``Q_act(t)``, chamber pressure ``P_ch(t)``, and
   deposited bead width/height ``(w(s), h(s))``.
2. **CPAP Part-Cooling Airflow & Thermal Shrinkage / Warping:**
   First-order radial blower spin-up (stock ``M106`` lag vs. pre-ramped
   lookahead), linear thermal CTE shrinkage (including concave ID hoop
   shrinkage), outer-corner thermal warp curl, and gravity-driven overhang /
   bridge sag attenuated by CPAP airflow.
3. **Surface Ringing, VFA Striation & Z-Seam Scar Modeling:**
   Combines post-corner structural ringing decay, CoreXY ``50x/rev`` motor
   cogging + ``2 mm`` GT2 belt tooth-mesh + ``1x/rev`` pulley runout VFA
   striations, and Z-seam start/stop bulge geometry directly onto the 3D bead
   surface.
4. **Compact Three.js-Ready Buffers & STL/PLY Export:**
   Outputs indexed ``float32`` positions/normals + ``uint32`` triangle indices +
   per-vertex defect attribute channels (``contour_error_um``,
   ``bead_width_err_pct``, ``ringing_um``, ``vfa_um``, ``thermal_droop_um``),
   plus zero-dependency ASCII/binary STL and PLY exporters.
5. **Automated Virtual Metrology Scorecard:**
   Grades OD/ID hole dimensional error, corner overshoot/rounding, ringing decay
   distance, VFA pitch/amplitude, Z-seam scar height, overhang droop, and
   retraction ooze/stringing with explicit unit suffixes (``_um``, ``_mm``,
   ``_pct``, ``_hz``) and pass/fail gates.

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import base64
import dataclasses
import math
import pathlib
import struct
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .digital_twin import (
    DigitalTwinConfig,
    DigitalTwinResult,
    _fit_pa_models,
    _infer_lead_time_s,
    _reconstruct_extrusion_and_move_index,
)
from .gcode_2d import Move2D, Sim2DResult
from .plant import PlantParams

if TYPE_CHECKING:
    from .wire_to_plant import WireToPlantResult


_GRAVITY_M_S2 = 9.80665
_KELVIN_OFFSET = 273.15

DEFECT_CHANNEL_NAMES: tuple[str, ...] = (
    "contour_error_um",
    "bead_width_err_pct",
    "ringing_um",
    "vfa_um",
    "thermal_droop_um",
)


# ---------------------------------------------------------------------------
# Configuration, Input Trajectory & Mesh Dataclasses
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class VirtualPrint3DConfig:
    """Physical and geometric parameters for 3D bead deposition & metrology."""

    # Bead geometry & mesh resolution
    line_width_mm: float = 0.45
    layer_height_mm: float = 0.20
    bead_sample_spacing_mm: float = 0.25
    cross_section_sides: int = 6
    visual_defect_exaggeration: float = 1.0

    # Viscoelastic melt-flow & PA parameters (consistent with DigitalTwinConfig)
    filament_diameter_mm: float = 1.75
    bowden_length_mm: float = 500.0
    bowden_compliance_um_per_n_at_500mm: float = 183.8
    filament_compliance_um_per_n: float | None = None
    melt_rheology_k_n_per_mm_s_n: float = 4.5
    melt_rheology_n: float = 0.45
    melt_chamber_tau_s: float = 0.0020
    pa_mode: str = "recipr"  # "recipr" | "linear" | "none"
    pa_smooth_time_s: float = 0.015
    e_amax_mm_s2: float = 10000.0
    e_vmax_mm_s: float = 120.0
    die_swell_factor: float = 1.0

    # CPAP cooling, thermal shrinkage & warping parameters
    cpap_spinup_ms: float = 200.0
    cpap_lookahead_ms: float = 0.0
    cpap_base_duty: float = 0.25
    cpap_bridge_duty: float = 1.00
    cpap_cooling_ready_duty: float = 0.85
    hotend_temp_c: float = 220.0
    glass_transition_temp_c: float = 60.0
    bed_temp_c: float = 60.0
    chamber_temp_c: float = 35.0
    thermal_cte_per_k: float = 6.8e-5
    shrinkage_effective_fraction: float = 0.35
    id_hoop_shrinkage_factor: float = 1.35
    warp_curl_um_per_k_mm: float = 0.003
    overhang_gravity_droop_base_um: float = 180.0
    overhang_cpap_attenuation: float = 2.0

    # VFA striation model parameters (CoreXY belt coordinates)
    belt_pitch_mm: float = 2.0
    rotation_distance_mm: float = 40.0
    vfa_cogging_amp_um: float = 1.6
    vfa_belt_mesh_amp_um: float = 2.2
    vfa_pulley_runout_amp_um: float = 3.0

    # Z-seam & retraction ooze/stringing parameters
    z_seam_base_scar_um: float = 18.0
    retraction_length_mm: float = 0.8
    retraction_speed_mm_s: float = 45.0
    ooze_melt_viscosity_pa_s: float = 280.0
    nozzle_orifice_mm: float = 0.40
    nozzle_land_length_mm: float = 0.80

    @property
    def effective_compliance_um_per_n(self) -> float:
        if self.filament_compliance_um_per_n is not None:
            return max(1e-3, float(self.filament_compliance_um_per_n))
        return max(
            1e-3,
            float(self.bowden_compliance_um_per_n_at_500mm) * (float(self.bowden_length_mm) / 500.0),
        )


@dataclasses.dataclass
class NozzleTrajectory3D:
    """Multi-layer simulated 3D nozzle trajectory input for bead sweeping & metrology."""

    t_s: np.ndarray
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    z_cmd_mm: np.ndarray
    x_act_mm: np.ndarray
    y_act_mm: np.ndarray
    z_act_mm: np.ndarray
    q_cmd_mm3_s: np.ndarray
    feature_labels: list[str]
    layer_idx: np.ndarray
    is_travel: np.ndarray
    q_act_mm3_s: np.ndarray | None = None
    cpap_duty: np.ndarray | None = None
    is_retract: np.ndarray | None = None
    e_cmd_mm: np.ndarray | None = None
    hotend_temp_c: np.ndarray | None = None
    move_idx: np.ndarray | None = None
    gcode_line: np.ndarray | None = None
    nominal_od_mm: float | None = None
    nominal_id_hole_mm: float | None = None
    printer_name: str = "SimulatedPrinter"
    source: str = "trajectory_3d"

    def __post_init__(self) -> None:
        self.t_s = np.asarray(self.t_s, dtype=np.float64)
        n = len(self.t_s)
        for name in ("x_cmd_mm", "y_cmd_mm", "z_cmd_mm", "x_act_mm", "y_act_mm", "z_act_mm", "q_cmd_mm3_s"):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} != t_s length {n}")
            setattr(self, name, arr)
        self.layer_idx = np.asarray(self.layer_idx, dtype=np.int32)
        self.is_travel = np.asarray(self.is_travel, dtype=bool)
        if len(self.layer_idx) != n or len(self.is_travel) != n or len(self.feature_labels) != n:
            raise ValueError("layer_idx, is_travel, and feature_labels must match t_s length")
        for opt_name, dtype in (
            ("q_act_mm3_s", np.float64),
            ("cpap_duty", np.float64),
            ("is_retract", bool),
            ("e_cmd_mm", np.float64),
            ("hotend_temp_c", np.float64),
            ("move_idx", np.int32),
            ("gcode_line", np.int32),
        ):
            val = getattr(self, opt_name)
            if val is not None:
                arr = np.asarray(val, dtype=dtype)
                if len(arr) != n:
                    raise ValueError(f"{opt_name} length {len(arr)} != t_s length {n}")
                setattr(self, opt_name, arr)


@dataclasses.dataclass
class BeadMesh3D:
    """Compact Three.js-ready 3D deposited-bead geometry with per-vertex defect channels."""

    positions: np.ndarray  # float32, shape (N_verts * 3,), mm
    normals: np.ndarray  # float32, shape (N_verts * 3,), unitless
    indices: np.ndarray  # uint32, shape (N_tris * 3,)
    contour_error_um: np.ndarray  # float32, shape (N_verts,)
    bead_width_err_pct: np.ndarray  # float32, shape (N_verts,)
    ringing_um: np.ndarray  # float32, shape (N_verts,)
    vfa_um: np.ndarray  # float32, shape (N_verts,)
    thermal_droop_um: np.ndarray  # float32, shape (N_verts,)
    layer_indices: np.ndarray  # int32, shape (N_verts,)
    vertex_count: int
    triangle_count: int
    layer_count: int
    bead_segment_count: int
    bounds_min_mm: tuple[float, float, float]
    bounds_max_mm: tuple[float, float, float]

    def defect_channels(self) -> dict[str, np.ndarray]:
        """Return mapping of all per-vertex defect channels."""
        return {
            "contour_error_um": self.contour_error_um,
            "bead_width_err_pct": self.bead_width_err_pct,
            "ringing_um": self.ringing_um,
            "vfa_um": self.vfa_um,
            "thermal_droop_um": self.thermal_droop_um,
        }

    def channel_ranges(self) -> dict[str, dict[str, float]]:
        """Return compact min/max/abs_p95 ranges for WebGL color-map scaling."""
        ranges: dict[str, dict[str, float]] = {}
        for name, arr in self.defect_channels().items():
            if len(arr) == 0:
                ranges[name] = {"min": 0.0, "max": 0.0, "abs_p95": 0.0}
            else:
                ranges[name] = {
                    "min": round(float(np.min(arr)), 4),
                    "max": round(float(np.max(arr)), 4),
                    "abs_p95": round(float(np.percentile(np.abs(arr), 95)), 4),
                }
        return ranges

    def to_threejs_dict(self, *, encoding: str = "list") -> dict[str, Any]:
        """Serialize into a compact Three.js BufferGeometry-ready dictionary.

        ``encoding="list"`` emits JSON-native number arrays; ``encoding="base64"``
        emits packed little-endian typed-array base64 strings for compact wire transfer.
        """
        if encoding not in ("list", "base64"):
            raise ValueError(f"Unsupported encoding {encoding!r}; expected 'list' or 'base64'")

        def _pack(arr: np.ndarray, item_size: int) -> dict[str, Any]:
            if encoding == "base64":
                le_dtype = arr.dtype.newbyteorder("<")
                raw = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
                return {
                    "itemSize": item_size,
                    "dtype": str(arr.dtype),
                    "encoding": "base64",
                    "data": base64.b64encode(raw).decode("ascii"),
                }
            return {
                "itemSize": item_size,
                "dtype": str(arr.dtype),
                "encoding": "list",
                "array": [round(float(v), 5) for v in arr.tolist()]
                if np.issubdtype(arr.dtype, np.floating)
                else arr.tolist(),
            }

        attrs: dict[str, Any] = {
            "position": _pack(self.positions, 3),
            "normal": _pack(self.normals, 3),
            "layer_index": _pack(self.layer_indices, 1),
        }
        for name, arr in self.defect_channels().items():
            attrs[name] = _pack(arr, 1)

        return {
            "format": "printsim_threejs_bead_geometry_v1",
            "units": {
                "position": "mm",
                "contour_error_um": "um",
                "bead_width_err_pct": "pct",
                "ringing_um": "um",
                "vfa_um": "um",
                "thermal_droop_um": "um",
            },
            "metadata": {
                "vertex_count": int(self.vertex_count),
                "triangle_count": int(self.triangle_count),
                "layer_count": int(self.layer_count),
                "bead_segment_count": int(self.bead_segment_count),
                "bounds_min_mm": [round(float(c), 4) for c in self.bounds_min_mm],
                "bounds_max_mm": [round(float(c), 4) for c in self.bounds_max_mm],
                "channel_ranges": self.channel_ranges(),
            },
            "index": _pack(self.indices, 1),
            "attributes": attrs,
        }


# ---------------------------------------------------------------------------
# Automated Virtual Metrology Thresholds, Gates & Scorecard
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class MetrologyThresholds:
    """Pass/fail acceptance gates for Automated Virtual Metrology."""

    max_od_abs_error_um: float = 150.0
    max_id_hole_abs_error_um: float = 200.0
    max_corner_overshoot_um: float = 80.0
    max_corner_rounding_um: float = 180.0
    max_ringing_decay_distance_mm: float = 12.0
    max_ringing_peak_um: float = 60.0
    max_vfa_rms_um: float = 12.0
    max_vfa_peak_um: float = 35.0
    max_z_seam_scar_height_um: float = 85.0
    max_overhang_droop_um: float = 120.0
    max_retraction_ooze_volume_mm3: float = 0.08
    max_retraction_string_length_mm: float = 1.5
    max_bead_width_err_p95_pct: float = 25.0


@dataclasses.dataclass(frozen=True)
class MetrologyGate:
    """Single pass/fail dimensional or surface quality gate."""

    name: str
    metric_key: str
    measured_value: float
    limit_value: float
    unit: str
    passed: bool
    margin_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "metric_key": self.metric_key,
            "measured_value": round(float(self.measured_value), 4),
            "limit_value": round(float(self.limit_value), 4),
            "unit": self.unit,
            "passed": bool(self.passed),
            "margin_pct": round(float(self.margin_pct), 2),
        }


@dataclasses.dataclass
class VirtualMetrologyScorecard:
    """Comprehensive automated virtual metrology grades with explicit unit suffixes."""

    # 1. OD / ID hole dimensional accuracy
    od_nominal_mm: float
    od_measured_mm: float
    od_error_um: float
    od_abs_error_um: float
    id_hole_nominal_mm: float
    id_hole_measured_mm: float
    id_hole_error_um: float
    id_hole_abs_error_um: float

    # 2. Corner overshoot & rounding
    corner_count: int
    corner_overshoot_um: float
    corner_rounding_um: float
    corner_max_error_um: float

    # 3. Post-corner ringing decay
    ringing_peak_um: float
    ringing_rms_um: float
    ringing_decay_distance_mm: float
    ringing_dominant_freq_hz: float

    # 4. VFA pitch & amplitude
    vfa_rms_um: float
    vfa_peak_um: float
    vfa_dominant_pitch_mm: float
    vfa_dominant_freq_hz: float

    # 5. Z-seam scar height
    z_seam_count: int
    z_seam_scar_height_um: float

    # 6. Overhang / bridge droop
    overhang_droop_max_um: float
    overhang_droop_mean_um: float
    uncooled_bridge_mm: float

    # 7. Retraction ooze / stringing
    retraction_travel_count: int
    retraction_ooze_volume_mm3: float
    retraction_string_length_mm: float
    retraction_ooze_score_pct: float

    # 8. Bead width & contour aggregates
    bead_width_err_p95_pct: float
    contour_error_rms_um: float
    contour_error_max_um: float

    # Pass/fail gates & aggregate score
    gates: list[MetrologyGate]
    passed: bool
    failed_gates: list[str]
    overall_score_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "od_nominal_mm": round(float(self.od_nominal_mm), 4),
            "od_measured_mm": round(float(self.od_measured_mm), 4),
            "od_error_um": round(float(self.od_error_um), 3),
            "od_abs_error_um": round(float(self.od_abs_error_um), 3),
            "id_hole_nominal_mm": round(float(self.id_hole_nominal_mm), 4),
            "id_hole_measured_mm": round(float(self.id_hole_measured_mm), 4),
            "id_hole_error_um": round(float(self.id_hole_error_um), 3),
            "id_hole_abs_error_um": round(float(self.id_hole_abs_error_um), 3),
            "corner_count": int(self.corner_count),
            "corner_overshoot_um": round(float(self.corner_overshoot_um), 3),
            "corner_rounding_um": round(float(self.corner_rounding_um), 3),
            "corner_max_error_um": round(float(self.corner_max_error_um), 3),
            "ringing_peak_um": round(float(self.ringing_peak_um), 3),
            "ringing_rms_um": round(float(self.ringing_rms_um), 3),
            "ringing_decay_distance_mm": round(float(self.ringing_decay_distance_mm), 4),
            "ringing_dominant_freq_hz": round(float(self.ringing_dominant_freq_hz), 2),
            "vfa_rms_um": round(float(self.vfa_rms_um), 3),
            "vfa_peak_um": round(float(self.vfa_peak_um), 3),
            "vfa_dominant_pitch_mm": round(float(self.vfa_dominant_pitch_mm), 4),
            "vfa_dominant_freq_hz": round(float(self.vfa_dominant_freq_hz), 2),
            "z_seam_count": int(self.z_seam_count),
            "z_seam_scar_height_um": round(float(self.z_seam_scar_height_um), 3),
            "overhang_droop_max_um": round(float(self.overhang_droop_max_um), 3),
            "overhang_droop_mean_um": round(float(self.overhang_droop_mean_um), 3),
            "uncooled_bridge_mm": round(float(self.uncooled_bridge_mm), 3),
            "retraction_travel_count": int(self.retraction_travel_count),
            "retraction_ooze_volume_mm3": round(float(self.retraction_ooze_volume_mm3), 5),
            "retraction_string_length_mm": round(float(self.retraction_string_length_mm), 4),
            "retraction_ooze_score_pct": round(float(self.retraction_ooze_score_pct), 2),
            "bead_width_err_p95_pct": round(float(self.bead_width_err_p95_pct), 3),
            "contour_error_rms_um": round(float(self.contour_error_rms_um), 3),
            "contour_error_max_um": round(float(self.contour_error_max_um), 3),
            "passed": bool(self.passed),
            "failed_gates": list(self.failed_gates),
            "overall_score_pct": round(float(self.overall_score_pct), 2),
            "gates": [g.to_dict() for g in self.gates],
        }


@dataclasses.dataclass
class VirtualPrint3DResult:
    """End-to-end 3D deposited-bead geometry and virtual metrology report."""

    printer_name: str
    source: str
    config: VirtualPrint3DConfig
    mesh: BeadMesh3D
    scorecard: VirtualMetrologyScorecard
    layer_summaries: list[dict[str, Any]]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "printer_name": self.printer_name,
            "source": self.source,
            "vertex_count": int(self.mesh.vertex_count),
            "triangle_count": int(self.mesh.triangle_count),
            "layer_count": int(self.mesh.layer_count),
            "bead_segment_count": int(self.mesh.bead_segment_count),
            "bounds_min_mm": [round(float(c), 4) for c in self.mesh.bounds_min_mm],
            "bounds_max_mm": [round(float(c), 4) for c in self.mesh.bounds_max_mm],
            "channel_ranges": self.mesh.channel_ranges(),
            "scorecard": self.scorecard.to_dict(),
            "layer_summaries": list(self.layer_summaries),
        }


# ---------------------------------------------------------------------------
# Internal SI Physics Solvers
# ---------------------------------------------------------------------------


def _solve_viscoelastic_melt_flow_si(
    t_s: np.ndarray,
    q_cmd_mm3_s: np.ndarray,
    v_xy_cmd_mm_s: np.ndarray,
    v_xy_act_mm_s: np.ndarray,
    is_travel: np.ndarray,
    cfg: VirtualPrint3DConfig,
    *,
    q_act_override_mm3_s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Solve coupled viscoelastic filament compliance + melt-chamber flow in strict SI.

    Returns
    -------
    q_act_mm3_s : ndarray
        Actual volumetric nozzle outflow (mm^3/s).
    p_chamber_pa : ndarray
        Nozzle melt-chamber driving pressure (Pa).
    bead_width_mm : ndarray
        Deposited bead width (mm).
    bead_height_mm : ndarray
        Deposited bead height (mm).
    bead_width_err_pct : ndarray
        Signed bead width percentage error vs nominal ``cfg.line_width_mm`` (%).
    """
    n = len(t_s)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z, z

    dt_arr = np.diff(t_s, prepend=t_s[0])
    pos_dt = dt_arr[dt_arr > 1e-9]
    dt_med = float(np.median(pos_dt)) if len(pos_dt) > 0 else 1e-3
    dt_arr = np.where(dt_arr > 1e-9, dt_arr, dt_med)

    # Strict SI geometry & rheology
    d_fil_m = cfg.filament_diameter_mm * 1e-3
    a_fil_m2 = 0.25 * math.pi * d_fil_m * d_fil_m
    c_m_per_n = cfg.effective_compliance_um_per_n * 1e-6
    inv_c = 1.0 / c_m_per_n
    n_rheo = float(cfg.melt_rheology_n)
    inv_n_rheo = 1.0 / n_rheo
    # Convert K_v from N/(mm/s)^n to SI N/(m/s)^n: (v_m_s * 1000)^n = 1000^n * v_m_s^n
    k_v_si = float(cfg.melt_rheology_k_n_per_mm_s_n) * (1000.0 ** n_rheo)
    tau_melt_s = max(float(cfg.melt_chamber_tau_s), 1e-5)

    q_cmd_m3_s = np.where(is_travel, 0.0, np.maximum(0.0, q_cmd_mm3_s)) * 1e-9
    v_e_cmd_m_s = q_cmd_m3_s / a_fil_m2

    if q_act_override_mm3_s is not None:
        q_act_m3_s = np.maximum(0.0, q_act_override_mm3_s) * 1e-9
        v_noz_m_s = q_act_m3_s / a_fil_m2
        # Steady + melt-lagged chamber force F_ch = K_v_si * v_noz^n
        f_ss = k_v_si * np.power(np.maximum(v_noz_m_s, 0.0), n_rheo)
        f_ch_n = np.empty(n, dtype=np.float64)
        fc = float(f_ss[0])
        for i in range(n):
            alpha = dt_arr[i] / (tau_melt_s + dt_arr[i])
            fc += alpha * (float(f_ss[i]) - fc)
            f_ch_n[i] = fc
        p_chamber_pa = f_ch_n / a_fil_m2
    else:
        # Fit PA model in mm/s units via shared helper, then integrate ODE in strict SI
        v_e_max_mm_s = max(float(np.max(v_e_cmd_m_s) * 1e3), 4.0)
        k_lin, a_nl, b_nl = _fit_pa_models(
            c_m_per_n * 1e3,
            float(cfg.melt_rheology_k_n_per_mm_s_n),
            n_rheo,
            v_e_max_mm_s,
        )
        v_e_mm_s = v_e_cmd_m_s * 1e3
        if cfg.pa_smooth_time_s > 2.0 * dt_med:
            half_w = max(1, int(round(0.5 * cfg.pa_smooth_time_s / dt_med)))
            tri = np.concatenate(
                [np.arange(1, half_w + 1), np.arange(half_w + 1, 0, -1)]
            ).astype(np.float64)
            tri /= np.sum(tri)
            v_e_pa_mm_s = np.convolve(np.pad(v_e_mm_s, half_w, mode="edge"), tri, mode="valid")
        else:
            v_e_pa_mm_s = v_e_mm_s

        mode = cfg.pa_mode.strip().lower()
        if mode == "linear":
            dx_pa_m = (k_lin * v_e_pa_mm_s) * 1e-3
        elif mode == "recipr":
            dx_pa_m = ((a_nl * v_e_pa_mm_s) / (1.0 + b_nl * v_e_pa_mm_s)) * 1e-3
        else:
            dx_pa_m = np.zeros(n, dtype=np.float64)

        e_cmd_m = np.cumsum(v_e_cmd_m_s * dt_arr)
        e_target_m = e_cmd_m + dx_pa_m
        v_mot_target_m_s = np.gradient(e_target_m, t_s, edge_order=1) if n > 1 else np.zeros(n)

        e_amax_m_s2 = cfg.e_amax_mm_s2 * 1e-3
        e_vmax_m_s = cfg.e_vmax_mm_s * 1e-3
        kp_e = 100.0
        brake_accel = 1.6 * e_amax_m_s2

        e_mot_m = float(e_target_m[0])
        v_mot_m_s = float(v_e_cmd_m_s[0])
        dx_m = float(dx_pa_m[0]) if v_e_cmd_m_s[0] > 1e-9 else 0.0
        f_ch = max(0.0, dx_m * inv_c)
        v_noz_m_s = np.empty(n, dtype=np.float64)
        p_chamber_pa = np.empty(n, dtype=np.float64)

        n_sub = 4
        for i in range(n):
            dt_i = float(dt_arr[i])
            dv_max = e_amax_m_s2 * dt_i
            e_err = float(e_target_m[i]) - e_mot_m
            abs_err = abs(e_err)
            v_corr_mag = min(kp_e * abs_err, math.sqrt(brake_accel * abs_err))
            v_corr = v_corr_mag if e_err >= 0.0 else -v_corr_mag
            v_des = float(v_mot_target_m_s[i]) + v_corr
            v_des = max(-e_vmax_m_s, min(e_vmax_m_s, v_des))

            dv = v_des - v_mot_m_s
            if abs(dv) > dv_max:
                v_mot_m_s += dv_max if dv > 0.0 else -dv_max
            else:
                v_mot_m_s = v_des
            e_mot_m += v_mot_m_s * dt_i

            dt_sub = dt_i / float(n_sub)
            beta = dt_sub / (tau_melt_s + dt_sub)
            one_m_beta = 1.0 - beta
            v_noz = 0.0
            for _ in range(n_sub):
                f_spring_pred = dx_m * inv_c if dx_m > 0.0 else 0.0
                f_pred = one_m_beta * f_ch + beta * f_spring_pred
                if f_pred > 1e-9:
                    ratio = f_pred / k_v_si
                    v_pred = ratio ** inv_n_rheo
                    dv_df = (inv_n_rheo / k_v_si) * (ratio ** (inv_n_rheo - 1.0))
                    jac = dv_df * beta * inv_c
                else:
                    v_pred = 0.0
                    jac = 0.0
                dx_m += dt_sub * (v_mot_m_s - v_pred) / (1.0 + dt_sub * jac)
                if dx_m < -0.002:
                    dx_m = -0.002
                f_spring_new = dx_m * inv_c if dx_m > 0.0 else 0.0
                f_ch = one_m_beta * f_ch + beta * f_spring_new
                v_noz = (f_ch / k_v_si) ** inv_n_rheo if f_ch > 1e-9 else 0.0
            v_noz_m_s[i] = v_noz
            p_chamber_pa[i] = f_ch / a_fil_m2

        q_act_m3_s = a_fil_m2 * v_noz_m_s

    q_act_mm3_s = q_act_m3_s * 1e9

    # Variable bead width & height from mass conservation (strict SI m^2)
    w0_m = cfg.line_width_mm * 1e-3
    h0_m = cfg.layer_height_mm * 1e-3
    v_xy_cmd_m_s = np.maximum(v_xy_cmd_mm_s * 1e-3, 1e-4)
    v_xy_act_m_s = np.maximum(v_xy_act_mm_s * 1e-3, 1e-4)

    bead_w_m = np.full(n, w0_m, dtype=np.float64)
    bead_h_m = np.full(n, h0_m, dtype=np.float64)
    active = (~is_travel) & (q_cmd_m3_s > 1e-10) & (v_xy_act_m_s > 2e-3)
    if np.any(active):
        a_act = q_act_m3_s[active] / v_xy_act_m_s[active]
        if q_act_override_mm3_s is not None:
            # Nominal bead cross-section is exact w0 * h0 (avoid derivative spikes in snapped CAD x_cmd)
            a_cmd = np.full_like(a_act, w0_m * h0_m)
        else:
            a_cmd = q_cmd_m3_s[active] / v_xy_cmd_m_s[active]
        area_ratio = np.clip((a_act / np.maximum(a_cmd, 1e-12)) * cfg.die_swell_factor, 0.15, 2.5)
        # Nozzle gap constrains height mostly; excess/deficit flow spreads laterally as width
        w_scale = np.power(area_ratio, 0.85)
        h_scale = np.power(area_ratio, 0.15)
        bead_w_m[active] = np.clip(w0_m * w_scale, 0.25 * w0_m, 2.2 * w0_m)
        bead_h_m[active] = np.clip(h0_m * h_scale, 0.65 * h0_m, 1.35 * h0_m)

    bead_width_mm = bead_w_m * 1e3
    bead_height_mm = bead_h_m * 1e3
    bead_width_err_pct = np.where(
        active,
        100.0 * (bead_width_mm - cfg.line_width_mm) / max(cfg.line_width_mm, 1e-6),
        0.0,
    )
    return q_act_mm3_s, p_chamber_pa, bead_width_mm, bead_height_mm, bead_width_err_pct


def _solve_cpap_duty_si(
    t_s: np.ndarray,
    feature_labels: Sequence[str],
    cfg: VirtualPrint3DConfig,
) -> np.ndarray:
    """First-order radial CPAP blower spin-up dynamics in SI (s)."""
    n = len(t_s)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    spinup_s = max(cfg.cpap_spinup_ms * 1e-3, 1e-4)
    lookahead_s = max(cfg.cpap_lookahead_ms * 1e-3, 0.0)
    tau_fan = spinup_s / math.log(10.0)

    is_overhang = np.array(
        [lbl.lower() in ("bridge", "overhang") for lbl in feature_labels],
        dtype=bool,
    )
    cmd = np.full(n, float(cfg.cpap_base_duty), dtype=np.float64)
    if np.any(is_overhang):
        idx = np.flatnonzero(is_overhang)
        # Find contiguous overhang/bridge runs and apply lookahead pre-ramp
        splits = np.where(np.diff(idx) > 1)[0] + 1
        for run in np.split(idx, splits):
            t0 = max(0.0, float(t_s[run[0]]) - lookahead_s)
            t1 = float(t_s[run[-1]])
            cmd[(t_s >= t0) & (t_s <= t1)] = float(cfg.cpap_bridge_duty)

    duty = np.empty(n, dtype=np.float64)
    cur = float(cmd[0])
    for i in range(n):
        dt_i = float(t_s[i] - t_s[i - 1]) if i > 0 else 1e-3
        dt_i = max(dt_i, 1e-6)
        alpha = dt_i / (tau_fan + dt_i)
        cur += alpha * (float(cmd[i]) - cur)
        duty[i] = cur
    return duty


def _compute_periodic_vfa_um(
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    cfg: VirtualPrint3DConfig,
) -> np.ndarray:
    """Periodic CoreXY VFA striation amplitude (um): 50x cogging + 2 mm GT2 + 1x runout."""
    s_a = x_mm + y_mm
    s_b = x_mm - y_mm
    rot_mm = max(float(cfg.rotation_distance_mm), 1.0)
    pitch_mm = max(float(cfg.belt_pitch_mm), 0.5)

    z_cog = (
        cfg.vfa_cogging_amp_um
        * 0.5
        * (
            np.sin(2.0 * math.pi * 50.0 * s_a / rot_mm)
            + np.sin(2.0 * math.pi * 50.0 * s_b / rot_mm)
        )
    )
    z_belt = (
        cfg.vfa_belt_mesh_amp_um
        * 0.5
        * (
            np.sin(2.0 * math.pi * s_a / pitch_mm)
            + np.sin(2.0 * math.pi * s_b / pitch_mm)
        )
    )
    z_runout = (
        cfg.vfa_pulley_runout_amp_um
        * 0.5
        * (
            np.sin(2.0 * math.pi * s_a / rot_mm + 0.4)
            + np.sin(2.0 * math.pi * s_b / rot_mm + 1.1)
        )
    )
    return z_cog + z_belt + z_runout


def _solve_thermal_shrinkage_and_droop_si(
    x_act_mm: np.ndarray,
    y_act_mm: np.ndarray,
    z_act_mm: np.ndarray,
    layer_idx: np.ndarray,
    is_travel: np.ndarray,
    feature_labels: Sequence[str],
    cpap_duty: np.ndarray,
    hotend_temp_c: np.ndarray,
    cfg: VirtualPrint3DConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply SI thermal CTE shrinkage, interlayer corner curl, and overhang gravity droop.

    Returns ``(x_dep_mm, y_dep_mm, z_dep_mm, thermal_droop_um)``.
    """
    n = len(x_act_mm)
    if n == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z, z

    # Strict SI coordinates & temperatures
    x_m = x_act_mm * 1e-3
    y_m = y_act_mm * 1e-3
    z_m = z_act_mm * 1e-3

    t_g_k = cfg.glass_transition_temp_c + _KELVIN_OFFSET
    t_ch_k = cfg.chamber_temp_c + _KELVIN_OFFSET
    t_hot_k = hotend_temp_c + _KELVIN_OFFSET

    # Effective linear thermal contraction strain during cooling from T_g to T_chamber
    dt_cool_k = max(0.0, t_g_k - t_ch_k)
    eps_lin = float(cfg.thermal_cte_per_k) * float(cfg.shrinkage_effective_fraction) * dt_cool_k
    eps_lin = min(max(eps_lin, 0.0), 0.05)

    ext_mask = ~is_travel
    if np.any(ext_mask):
        cx_m = float(np.mean(x_m[ext_mask]))
        cy_m = float(np.mean(y_m[ext_mask]))
    else:
        cx_m, cy_m = float(np.mean(x_m)), float(np.mean(y_m))

    # In-plane thermal contraction around part centroid
    x_shrunk_m = cx_m + (x_m - cx_m) * (1.0 - eps_lin)
    y_shrunk_m = cy_m + (y_m - cy_m) * (1.0 - eps_lin)

    # Extra concave hoop contraction on inner hole loops
    is_hole = np.array(
        [lbl.lower() in ("hole", "inner_hole", "id_hole") for lbl in feature_labels],
        dtype=bool,
    )
    if np.any(is_hole & ext_mask):
        h_mask = is_hole & ext_mask
        hx_m = float(np.mean(x_shrunk_m[h_mask]))
        hy_m = float(np.mean(y_shrunk_m[h_mask]))
        extra_eps = eps_lin * max(0.0, float(cfg.id_hoop_shrinkage_factor) - 1.0)
        x_shrunk_m[h_mask] = hx_m + (x_shrunk_m[h_mask] - hx_m) * (1.0 - extra_eps)
        y_shrunk_m[h_mask] = hy_m + (y_shrunk_m[h_mask] - hy_m) * (1.0 - extra_eps)

    # Interlayer thermal warp curl on outer perimeter corners (upper layers curl gently upward)
    r_from_center_m = np.hypot(x_m - cx_m, y_m - cy_m)
    layer_factor = 1.0 - np.exp(-np.maximum(layer_idx.astype(np.float64), 0.0) / 4.0)
    # warp_curl_um_per_k_mm -> m / (K * m) = 1e-6 / 1e-3 = 1e-3 / K
    warp_coeff_per_k = float(cfg.warp_curl_um_per_k_mm) * 1e-3
    dz_warp_m = np.where(
        ext_mask,
        np.minimum(warp_coeff_per_k * dt_cool_k * r_from_center_m * layer_factor, 2.5e-4),
        0.0,
    )

    # Overhang & bridge gravitational thermal droop (strict SI m -> um)
    droop_m = np.zeros(n, dtype=np.float64)
    is_ovh = np.array(
        [lbl.lower() in ("bridge", "overhang") for lbl in feature_labels],
        dtype=bool,
    ) & ext_mask
    if np.any(is_ovh):
        ovh_idx = np.flatnonzero(is_ovh)
        splits = np.where(np.diff(ovh_idx) > 1)[0] + 1
        base_sag_m = float(cfg.overhang_gravity_droop_base_um) * 1e-6
        k_cool = float(cfg.overhang_cpap_attenuation)
        for run in np.split(ovh_idx, splits):
            if len(run) < 2:
                continue
            dx_r = np.diff(x_m[run], prepend=x_m[run[0]])
            dy_r = np.diff(y_m[run], prepend=y_m[run[0]])
            s_r = np.cumsum(np.hypot(dx_r, dy_r))
            span_m = max(float(s_r[-1]), 1e-4)
            u = s_r / span_m
            is_bridge_run = feature_labels[int(run[0])].lower() == "bridge"
            # Pinned-pinned parabolic beam sag for bridge; cantilever profile for open overhang
            shape = (4.0 * u * (1.0 - u)) if is_bridge_run else np.power(u, 1.4)
            shape = np.maximum(shape, 0.15)  # Nonzero droop near uncooled start of span
            span_scale = math.sqrt(span_m / 0.010)  # Normalized to 10 mm reference span
            superheat = np.clip((t_hot_k[run] - t_g_k) / 160.0, 0.4, 2.0)
            cool_factor = np.exp(-k_cool * np.clip(cpap_duty[run], 0.0, 1.0))
            g_scale = _GRAVITY_M_S2 / 9.80665
            droop_m[run] = base_sag_m * span_scale * shape * superheat * cool_factor * g_scale

    z_dep_m = z_m + dz_warp_m - droop_m
    return x_shrunk_m * 1e3, y_shrunk_m * 1e3, z_dep_m * 1e3, droop_m * 1e6


# ---------------------------------------------------------------------------
# Extruding Run Extraction, Ringing / Corner / Loop Metrology
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _BeadRun:
    """Single continuous extruding path on one layer."""

    indices: np.ndarray
    layer_idx: int
    feature: str
    is_closed: bool
    s_mm: np.ndarray
    x_cmd_mm: np.ndarray
    y_cmd_mm: np.ndarray
    x_dep_mm: np.ndarray
    y_dep_mm: np.ndarray
    z_dep_mm: np.ndarray
    width_mm: np.ndarray
    height_mm: np.ndarray
    width_err_pct: np.ndarray
    contour_err_um: np.ndarray
    signed_normal_err_um: np.ndarray
    ringing_um: np.ndarray
    vfa_um: np.ndarray
    droop_um: np.ndarray
    seam_bump_um: np.ndarray
    v_xy_mm_s: np.ndarray


def _extract_continuous_runs(
    traj: NozzleTrajectory3D,
    x_dep_mm: np.ndarray,
    y_dep_mm: np.ndarray,
    z_dep_mm: np.ndarray,
    bead_width_mm: np.ndarray,
    bead_height_mm: np.ndarray,
    bead_width_err_pct: np.ndarray,
    thermal_droop_um: np.ndarray,
    v_xy_act_mm_s: np.ndarray,
    cfg: VirtualPrint3DConfig,
) -> tuple[list[_BeadRun], dict[str, Any]]:
    """Split trajectory into continuous extruding runs & compute ringing, corner, seam channels."""
    n = len(traj.t_s)
    ext = (~traj.is_travel) & (traj.q_cmd_mm3_s > 0.05)
    ext_idx = np.flatnonzero(ext)
    if len(ext_idx) < 2:
        return [], {
            "corner_count": 0,
            "corner_overshoot_um": 0.0,
            "corner_rounding_um": 0.0,
            "corner_max_error_um": 0.0,
            "ringing_peak_um": 0.0,
            "ringing_rms_um": 0.0,
            "ringing_decay_distance_mm": 0.0,
            "ringing_dominant_freq_hz": 0.0,
            "z_seam_count": 0,
            "z_seam_scar_height_um": 0.0,
        }

    # Split runs on non-contiguous index, layer change, or large XY teleport (> 1.5 mm)
    breaks = [0]
    for k in range(1, len(ext_idx)):
        i_prev = int(ext_idx[k - 1])
        i_cur = int(ext_idx[k])
        jump_mm = math.hypot(
            float(traj.x_cmd_mm[i_cur] - traj.x_cmd_mm[i_prev]),
            float(traj.y_cmd_mm[i_cur] - traj.y_cmd_mm[i_prev]),
        )
        if (
            (i_cur - i_prev) > 1
            or int(traj.layer_idx[i_cur]) != int(traj.layer_idx[i_prev])
            or jump_mm > 1.5
        ):
            breaks.append(k)
    breaks.append(len(ext_idx))

    runs: list[_BeadRun] = []
    corner_overshoots: list[float] = []
    corner_roundings: list[float] = []
    corner_max_errs: list[float] = []
    ringing_decays_mm: list[float] = []
    ringing_freqs_hz: list[float] = []
    ringing_peaks_um: list[float] = []
    ringing_sq_vals: list[float] = []
    seam_heights_um: list[float] = []

    for b0, b1 in zip(breaks[:-1], breaks[1:]):
        r_idx = ext_idx[b0:b1]
        if len(r_idx) < 3:
            continue

        xc = traj.x_cmd_mm[r_idx]
        yc = traj.y_cmd_mm[r_idx]
        xa = traj.x_act_mm[r_idx]
        ya = traj.y_act_mm[r_idx]
        xd = x_dep_mm[r_idx]
        yd = y_dep_mm[r_idx]
        zd = z_dep_mm[r_idx]

        dxc = np.diff(xc, prepend=xc[0])
        dyc = np.diff(yc, prepend=yc[0])
        seg_len = np.hypot(dxc, dyc)
        s_raw = np.cumsum(seg_len)
        total_len = float(s_raw[-1])
        if total_len < 0.2:
            continue

        # Resample run onto uniform spatial arc-length grid for compact, crisp mesh & FFT
        ds = max(float(cfg.bead_sample_spacing_mm), total_len / 1200.0)
        # Keep fine resolution on short runs so corners/circles are well-resolved
        ds = min(ds, max(0.05, total_len / 24.0))
        n_s = max(6, int(round(total_len / ds)) + 1)
        s_grid = np.linspace(0.0, total_len, n_s)

        s_mono, uniq = np.unique(s_raw, return_index=True)
        if len(s_mono) < 3:
            continue

        def _interp(arr: np.ndarray) -> np.ndarray:
            return np.interp(s_grid, s_mono, arr[uniq])

        xc_s = _interp(xc)
        yc_s = _interp(yc)
        xa_s = _interp(xa)
        ya_s = _interp(ya)
        xd_s = _interp(xd)
        yd_s = _interp(yd)
        zd_s = _interp(zd)
        w_s = _interp(bead_width_mm[r_idx])
        h_s = _interp(bead_height_mm[r_idx])
        werr_s = _interp(bead_width_err_pct[r_idx])
        droop_s = _interp(thermal_droop_um[r_idx])
        v_s = _interp(v_xy_act_mm_s[r_idx])
        t_run_s = _interp(traj.t_s[r_idx])

        # Local unit tangent along commanded path
        tx = np.gradient(xc_s, s_grid, edge_order=1)
        ty = np.gradient(yc_s, s_grid, edge_order=1)
        t_norm = np.maximum(np.hypot(tx, ty), 1e-9)
        tx /= t_norm
        ty /= t_norm
        # Left normal (-ty, tx)
        nx_l = -ty
        ny_l = tx

        # Signed perpendicular error (actual vs commanded, um) and Euclidean contour error (um)
        ex_mm = xa_s - xc_s
        ey_mm = ya_s - yc_s
        signed_norm_um = (ex_mm * nx_l + ey_mm * ny_l) * 1000.0
        contour_um = np.hypot(ex_mm, ey_mm) * 1000.0

        # Detect sharp corners along commanded path (turn angle >= 30 deg)
        # Use finite-difference chord directions +/- window around each point
        win = max(1, int(round(0.6 / max(ds, 1e-3))))
        turn_rad = np.zeros(n_s, dtype=np.float64)
        turn_sign = np.zeros(n_s, dtype=np.float64)
        for j in range(win, n_s - win):
            v1x = xc_s[j] - xc_s[j - win]
            v1y = yc_s[j] - yc_s[j - win]
            v2x = xc_s[j + win] - xc_s[j]
            v2y = yc_s[j + win] - yc_s[j]
            n1 = math.hypot(v1x, v1y)
            n2 = math.hypot(v2x, v2y)
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            u1x, u1y = v1x / n1, v1y / n1
            u2x, u2y = v2x / n2, v2y / n2
            dot = max(-1.0, min(1.0, u1x * u2x + u1y * u2y))
            cross = u1x * u2y - u1y * u2x
            turn_rad[j] = math.acos(dot)
            turn_sign[j] = 1.0 if cross >= 0.0 else -1.0

        # Non-maximum suppression for distinct corners (separated by >= 2.0 mm)
        min_corner_sep = max(3, int(round(2.0 / max(ds, 1e-3))))
        corner_indices: list[int] = []
        cand = np.flatnonzero(turn_rad >= math.radians(30.0))
        if len(cand) > 0:
            order = cand[np.argsort(-turn_rad[cand])]
            for idx_c in order:
                if all(abs(int(idx_c) - prev) >= min_corner_sep for prev in corner_indices):
                    corner_indices.append(int(idx_c))
            corner_indices.sort()

        # High-pass ringing channel: subtract local slow baseline (window ~ 4 mm)
        hp_win = max(3, int(round(4.0 / max(ds, 1e-3))) | 1)
        if hp_win < n_s:
            kernel = np.ones(hp_win, dtype=np.float64) / float(hp_win)
            pad_h = hp_win // 2
            baseline = np.convolve(np.pad(signed_norm_um, pad_h, mode="edge"), kernel, mode="valid")
            ringing_um = signed_norm_um - baseline
        else:
            ringing_um = signed_norm_um - float(np.mean(signed_norm_um))

        # Evaluate corner rounding, overshoot, and post-corner ringing decay
        for ci in corner_indices:
            # Bisector pointing toward inside of turn
            i_pre = max(0, ci - win)
            i_post = min(n_s - 1, ci + win)
            u_in_x = xc_s[ci] - xc_s[i_pre]
            u_in_y = yc_s[ci] - yc_s[i_pre]
            u_out_x = xc_s[i_post] - xc_s[ci]
            u_out_y = yc_s[i_post] - yc_s[ci]
            n_in = max(math.hypot(u_in_x, u_in_y), 1e-9)
            n_out = max(math.hypot(u_out_x, u_out_y), 1e-9)
            u_in_x, u_in_y = u_in_x / n_in, u_in_y / n_in
            u_out_x, u_out_y = u_out_x / n_out, u_out_y / n_out
            # Inward bisector = u_out - u_in
            bx = u_out_x - u_in_x
            by = u_out_y - u_in_y
            bn = max(math.hypot(bx, by), 1e-9)
            bx /= bn
            by /= bn

            # Window +/- 1.5 mm around corner apex
            cw = max(2, int(round(1.5 / max(ds, 1e-3))))
            sl = slice(max(0, ci - cw), min(n_s, ci + cw + 1))
            dx_c = (xa_s[sl] - xc_s[sl]) * 1000.0
            dy_c = (ya_s[sl] - yc_s[sl]) * 1000.0
            proj_inward = dx_c * bx + dy_c * by
            # Positive projection along inward bisector = corner rounding (inside-cut)
            # Negative projection = overshoot outside corner, plus PA bulge contribution
            rnd_um = max(0.0, float(np.max(proj_inward)))
            pa_bulge_um = max(0.0, float(np.max(w_s[sl] - cfg.line_width_mm)) * 500.0)
            ovr_um = max(0.0, float(np.max(-proj_inward))) + 0.5 * pa_bulge_um
            corner_roundings.append(rnd_um)
            corner_overshoots.append(ovr_um)
            corner_max_errs.append(float(np.max(contour_um[sl])))

            # Post-corner ringing segment: from +0.5 mm to +18 mm after corner
            s_start = s_grid[ci] + 0.5
            s_end = min(total_len, s_grid[ci] + 18.0)
            post_mask = (s_grid >= s_start) & (s_grid <= s_end)
            post_idx = np.flatnonzero(post_mask)
            if len(post_idx) >= 8:
                r_post = np.abs(ringing_um[post_idx])
                pk = float(np.max(r_post))
                ringing_peaks_um.append(pk)
                ringing_sq_vals.extend((ringing_um[post_idx] ** 2).tolist())
                if pk > 0.5:
                    # Decay distance: farthest post-corner offset where ringing >= max(2.0 um, 0.25*pk)
                    thresh = max(2.0, 0.25 * pk)
                    above = np.flatnonzero(r_post >= thresh)
                    decay_mm = float(s_grid[post_idx[int(above[-1])]] - s_grid[ci]) if len(above) > 0 else 0.0
                    ringing_decays_mm.append(max(0.0, decay_mm))

                    # Estimate ringing frequency via zero-crossings or FFT in post-corner time
                    t_post = t_run_s[post_idx]
                    dt_post = float(np.median(np.diff(t_post))) if len(t_post) > 1 else 0.0
                    if dt_post > 1e-6 and len(post_idx) >= 12:
                        sig = ringing_um[post_idx] - float(np.mean(ringing_um[post_idx]))
                        spec = np.abs(np.fft.rfft(sig))
                        freqs = np.fft.rfftfreq(len(sig), d=dt_post)
                        valid_f = (freqs >= 15.0) & (freqs <= 400.0)
                        if np.any(valid_f) and float(np.max(spec[valid_f])) > 1e-6:
                            f_dom = float(freqs[valid_f][int(np.argmax(spec[valid_f]))])
                            ringing_freqs_hz.append(f_dom)

        # VFA striation channel along deposited wall
        vfa_s = _compute_periodic_vfa_um(xd_s, yd_s, cfg)

        # Z-seam scar localized at loop start/closure
        close_dist_mm = math.hypot(float(xc_s[-1] - xc_s[0]), float(yc_s[-1] - yc_s[0]))
        is_closed = close_dist_mm <= max(1.2, 2.5 * cfg.line_width_mm) and total_len >= 4.0
        seam_bump = np.zeros(n_s, dtype=np.float64)
        if is_closed or total_len >= 6.0:
            # Scar scales with baseline overlap + PA start/end transient width error near seam
            i_edge = min(max(1, n_s // 10), max(1, n_s - 2))
            w_start_err_um = abs(float(np.median(w_s[: i_edge + 1])) - cfg.line_width_mm) * 1000.0
            w_end_err_um = abs(float(np.median(w_s[-(i_edge + 1) :])) - cfg.line_width_mm) * 1000.0
            scar_h_um = float(cfg.z_seam_base_scar_um) + 0.45 * 0.5 * (w_start_err_um + w_end_err_um)
            seam_heights_um.append(scar_h_um)
            # Localized Gaussian bulge around start (s=0) and end (s=total_len)
            sigma_mm = 0.65
            seam_bump = scar_h_um * (
                np.exp(-0.5 * (s_grid / sigma_mm) ** 2)
                + np.exp(-0.5 * ((total_len - s_grid) / sigma_mm) ** 2)
            )
            seam_bump = np.minimum(seam_bump, scar_h_um * 1.15)

        # Majority feature label for this run
        run_feats = [traj.feature_labels[int(i)] for i in r_idx]
        feat_name = max(set(run_feats), key=run_feats.count)

        runs.append(
            _BeadRun(
                indices=r_idx,
                layer_idx=int(traj.layer_idx[int(r_idx[0])]),
                feature=feat_name,
                is_closed=is_closed,
                s_mm=s_grid,
                x_cmd_mm=xc_s,
                y_cmd_mm=yc_s,
                x_dep_mm=xd_s,
                y_dep_mm=yd_s,
                z_dep_mm=zd_s,
                width_mm=w_s,
                height_mm=h_s,
                width_err_pct=werr_s,
                contour_err_um=contour_um,
                signed_normal_err_um=signed_norm_um,
                ringing_um=ringing_um,
                vfa_um=vfa_s,
                droop_um=droop_s,
                seam_bump_um=seam_bump,
                v_xy_mm_s=v_s,
            )
        )

    # Fallback ringing summary if no sharp corners were detected (e.g. pure circle)
    if not ringing_peaks_um and runs:
        all_r = np.concatenate([r.ringing_um for r in runs])
        ring_pk = float(np.max(np.abs(all_r)))
        ring_rms = float(np.sqrt(np.mean(all_r ** 2)))
    else:
        ring_pk = float(max(ringing_peaks_um)) if ringing_peaks_um else 0.0
        ring_rms = float(math.sqrt(float(np.mean(ringing_sq_vals)))) if ringing_sq_vals else 0.0

    stats = {
        "corner_count": len(corner_overshoots),
        "corner_overshoot_um": float(max(corner_overshoots)) if corner_overshoots else 0.0,
        "corner_rounding_um": float(max(corner_roundings)) if corner_roundings else 0.0,
        "corner_max_error_um": float(max(corner_max_errs)) if corner_max_errs else 0.0,
        "ringing_peak_um": ring_pk,
        "ringing_rms_um": ring_rms,
        "ringing_decay_distance_mm": float(np.mean(ringing_decays_mm)) if ringing_decays_mm else 0.0,
        "ringing_dominant_freq_hz": float(np.median(ringing_freqs_hz)) if ringing_freqs_hz else 0.0,
        "z_seam_count": len(seam_heights_um),
        "z_seam_scar_height_um": float(np.percentile(seam_heights_um, 90)) if seam_heights_um else 0.0,
    }
    return runs, stats


def _evaluate_od_id_dimensional_metrology(
    runs: Sequence[_BeadRun],
    traj: NozzleTrajectory3D,
    cfg: VirtualPrint3DConfig,
) -> dict[str, float]:
    """Measure outer dimension (OD) and inner hole diameter (ID) errors in um."""
    # Separate candidate outer loops vs inner hole loops
    outer_runs = [
        r for r in runs if r.feature.lower() in ("outer_wall", "default") and (r.is_closed or len(r.s_mm) >= 12)
    ]
    # A seam can stop short under pressure relief while both spans are
    # measurable. Do not infer a two-axis dimension from a single line.
    outer_runs = [r for r in outer_runs if min(np.ptp(r.x_cmd_mm), np.ptp(r.y_cmd_mm)) > cfg.line_width_mm]

    hole_runs = [
        r for r in runs if r.feature.lower() in ("hole", "inner_hole", "id_hole")
    ]
    if traj.nominal_id_hole_mm is not None:
        hole_runs = [r for r in hole_runs if r.is_closed]
    if not hole_runs:
        # Auto-detect closed inner loops strictly contained inside the outer bounding box
        if outer_runs:
            ox_min = min(float(np.min(r.x_cmd_mm)) for r in outer_runs)
            ox_max = max(float(np.max(r.x_cmd_mm)) for r in outer_runs)
            oy_min = min(float(np.min(r.y_cmd_mm)) for r in outer_runs)
            oy_max = max(float(np.max(r.y_cmd_mm)) for r in outer_runs)
            outer_ids = {id(r) for r in outer_runs}
            for r in runs:
                if id(r) in outer_ids or not r.is_closed:
                    continue
                if (
                    float(np.min(r.x_cmd_mm)) > ox_min + 1.0
                    and float(np.max(r.x_cmd_mm)) < ox_max - 1.0
                    and float(np.min(r.y_cmd_mm)) > oy_min + 1.0
                    and float(np.max(r.y_cmd_mm)) < oy_max - 1.0
                ):
                    hole_runs.append(r)

    # Measure OD (mean X & Y outer-to-outer span including half-bead width on each side)
    if outer_runs:
        od_nom_vals: list[float] = []
        od_meas_vals: list[float] = []
        for r in outer_runs:
            w_half_nom = 0.5 * cfg.line_width_mm
            w_half_act = 0.5 * float(np.mean(r.width_mm))
            sx_nom = (float(np.max(r.x_cmd_mm)) - float(np.min(r.x_cmd_mm))) + 2.0 * w_half_nom
            sy_nom = (float(np.max(r.y_cmd_mm)) - float(np.min(r.y_cmd_mm))) + 2.0 * w_half_nom
            sx_act = (float(np.max(r.x_dep_mm)) - float(np.min(r.x_dep_mm))) + 2.0 * w_half_act
            sy_act = (float(np.max(r.y_dep_mm)) - float(np.min(r.y_dep_mm))) + 2.0 * w_half_act
            od_nom_vals.append(0.5 * (sx_nom + sy_nom))
            od_meas_vals.append(0.5 * (sx_act + sy_act))
        od_nom = float(traj.nominal_od_mm) if traj.nominal_od_mm is not None else float(np.mean(od_nom_vals))
        od_meas = float(np.mean(od_meas_vals))
        od_err_um = (od_meas - od_nom) * 1000.0
    else:
        od_nom = float(traj.nominal_od_mm or 0.0)
        od_meas = 0.0
        od_err_um = -1000.0 * od_nom

    # Measure ID hole (inner clearance diameter = centerline diameter minus full bead width)
    if hole_runs:
        id_nom_vals: list[float] = []
        id_meas_vals: list[float] = []
        for r in hole_runs:
            cx_c = 0.5 * (float(np.max(r.x_cmd_mm)) + float(np.min(r.x_cmd_mm)))
            cy_c = 0.5 * (float(np.max(r.y_cmd_mm)) + float(np.min(r.y_cmd_mm)))
            r_nom_cl = float(np.mean(np.hypot(r.x_cmd_mm - cx_c, r.y_cmd_mm - cy_c)))
            cx_d = 0.5 * (float(np.max(r.x_dep_mm)) + float(np.min(r.x_dep_mm)))
            cy_d = 0.5 * (float(np.max(r.y_dep_mm)) + float(np.min(r.y_dep_mm)))
            r_act_cl = float(np.mean(np.hypot(r.x_dep_mm - cx_d, r.y_dep_mm - cy_d)))
            d_nom = max(0.0, 2.0 * r_nom_cl - cfg.line_width_mm)
            d_act = max(0.0, 2.0 * r_act_cl - float(np.mean(r.width_mm)))
            id_nom_vals.append(d_nom)
            id_meas_vals.append(d_act)
        id_nom = float(traj.nominal_id_hole_mm) if traj.nominal_id_hole_mm is not None else float(np.mean(id_nom_vals))
        id_meas = float(np.mean(id_meas_vals))
        id_err_um = (id_meas - id_nom) * 1000.0
    else:
        id_nom = float(traj.nominal_id_hole_mm or 0.0)
        id_meas = 0.0
        id_err_um = -1000.0 * id_nom

    return {
        "has_outer": bool(outer_runs),
        "has_hole": bool(hole_runs),
        "od_nominal_mm": od_nom,
        "od_measured_mm": od_meas,
        "od_error_um": od_err_um,
        "od_abs_error_um": abs(od_err_um),
        "id_hole_nominal_mm": id_nom,
        "id_hole_measured_mm": id_meas,
        "id_hole_error_um": id_err_um,
        "id_hole_abs_error_um": abs(id_err_um),
    }


def _evaluate_vfa_spectrum(runs: Sequence[_BeadRun]) -> dict[str, float]:
    """Compute VFA RMS, peak, dominant spatial pitch (mm), and equivalent frequency (Hz)."""
    if not runs:
        return {
            "vfa_rms_um": 0.0,
            "vfa_peak_um": 0.0,
            "vfa_dominant_pitch_mm": 0.0,
            "vfa_dominant_freq_hz": 0.0,
        }
    outer = [r for r in runs if r.feature.lower() in ("outer_wall", "default")] or list(runs)
    vfa_all = np.concatenate([r.vfa_um for r in outer])
    vfa_rms_um = float(np.sqrt(np.mean(vfa_all ** 2)))
    vfa_peak_um = float(np.max(np.abs(vfa_all)))

    # Spatial FFT on longest outer wall run to extract dominant VFA wavelength (pitch_mm)
    longest = max(outer, key=lambda r: float(r.s_mm[-1]))
    dom_pitch_mm = 0.0
    dom_freq_hz = 0.0
    if len(longest.s_mm) >= 16:
        ds_mm = float(longest.s_mm[1] - longest.s_mm[0])
        if ds_mm > 1e-6:
            sig = longest.vfa_um - float(np.mean(longest.vfa_um))
            win = np.hanning(len(sig))
            spec = np.abs(np.fft.rfft(sig * win))
            spatial_freqs = np.fft.rfftfreq(len(sig), d=ds_mm)  # cycles / mm
            # Physical VFA pitches: 0.4 mm (cogging) .. 50 mm (pulley runout)
            valid = (spatial_freqs >= 0.02) & (spatial_freqs <= 2.5)
            if np.any(valid) and float(np.max(spec[valid])) > 1e-9:
                f_sp = float(spatial_freqs[valid][int(np.argmax(spec[valid]))])
                dom_pitch_mm = 1.0 / f_sp
                v_med = float(np.median(longest.v_xy_mm_s[longest.v_xy_mm_s > 5.0])) if np.any(longest.v_xy_mm_s > 5.0) else 0.0
                dom_freq_hz = v_med * f_sp

    return {
        "vfa_rms_um": vfa_rms_um,
        "vfa_peak_um": vfa_peak_um,
        "vfa_dominant_pitch_mm": dom_pitch_mm,
        "vfa_dominant_freq_hz": dom_freq_hz,
    }


def _evaluate_retraction_ooze_si(
    traj: NozzleTrajectory3D,
    p_chamber_pa: np.ndarray,
    cfg: VirtualPrint3DConfig,
) -> dict[str, float | int]:
    """Model Hagen-Poiseuille capillary ooze & stringing during travels/retractions in strict SI."""
    n = len(traj.t_s)
    travel_mask = traj.is_travel.copy()
    if traj.is_retract is not None:
        travel_mask = travel_mask | traj.is_retract
    tr_idx = np.flatnonzero(travel_mask)
    if len(tr_idx) == 0:
        return {
            "retraction_travel_count": 0,
            "retraction_ooze_volume_mm3": 0.0,
            "retraction_string_length_mm": 0.0,
            "retraction_ooze_score_pct": 0.0,
        }

    # Strict SI capillary & compliance parameters
    d_fil_m = cfg.filament_diameter_mm * 1e-3
    a_fil_m2 = 0.25 * math.pi * d_fil_m * d_fil_m
    c_m_per_n = cfg.effective_compliance_um_per_n * 1e-6
    r_noz_m = 0.5 * cfg.nozzle_orifice_mm * 1e-3
    l_land_m = max(cfg.nozzle_land_length_mm * 1e-3, 1e-4)
    mu_pa_s = max(float(cfg.ooze_melt_viscosity_pa_s), 10.0)
    retract_m = max(0.0, float(cfg.retraction_length_mm) * 1e-3)
    # Hagen-Poiseuille hydraulic conductance G_h = pi * r^4 / (8 * mu * L) [m^3 / (s * Pa)]
    g_hyd = (math.pi * (r_noz_m ** 4)) / (8.0 * mu_pa_s * l_land_m)
    # Hydraulic capacitance of compressed filament column C_h = C_m_per_n * A_fil^2 [m^3 / Pa]
    c_hyd = c_m_per_n * (a_fil_m2 ** 2)
    tau_ooze_s = max(c_hyd / max(g_hyd, 1e-24), 0.02)

    # Pressure relieved by retraction stroke: dP = (retract_m / C_m_per_n) / A_fil
    dp_retract_pa = (retract_m / c_m_per_n) / a_fil_m2

    splits = np.where(np.diff(tr_idx) > 1)[0] + 1
    total_ooze_m3 = 0.0
    max_string_m = 0.0
    travel_count = 0

    for run in np.split(tr_idx, splits):
        i0 = int(run[0])
        i1 = int(run[-1])
        # Only count travels that follow active extrusion (not initial approach)
        if i0 == 0 or float(np.max(traj.q_cmd_mm3_s[:i0])) < 0.05:
            continue
        travel_count += 1
        t_dur_s = max(float(traj.t_s[i1] - traj.t_s[i0]), 1e-4)
        travel_dist_m = math.hypot(
            float(traj.x_act_mm[i1] - traj.x_act_mm[i0]) * 1e-3,
            float(traj.y_act_mm[i1] - traj.y_act_mm[i0]) * 1e-3,
        )
        p_pre = float(p_chamber_pa[max(0, i0 - 1)])
        # Residual chamber pressure after retraction relief + tiny thermal gravity head (~1.5 kPa)
        p_res0 = max(0.0, p_pre - dp_retract_pa) + (1500.0 if retract_m < 2e-4 else 0.0)
        if p_res0 <= 0.0:
            continue
        # Analytic integral of Q_ooze(t) = G_h * p_res0 * exp(-t / tau_ooze) over [0, t_dur]
        v_ooze_m3 = g_hyd * p_res0 * tau_ooze_s * (1.0 - math.exp(-t_dur_s / tau_ooze_s))
        total_ooze_m3 += v_ooze_m3
        # String length scaled by drawn wispy filament diameter (~0.12 mm) capped at travel distance
        a_string_m2 = 0.25 * math.pi * (0.12e-3 ** 2)
        string_m = min(travel_dist_m, v_ooze_m3 / a_string_m2)
        if string_m > max_string_m:
            max_string_m = string_m

    ooze_mm3 = total_ooze_m3 * 1e9
    string_mm = max_string_m * 1e3
    # Normalized ooze severity score (0 = spotless, 100 = severe stringing >= 0.20 mm^3)
    ooze_score_pct = min(100.0, 100.0 * (ooze_mm3 / 0.20))
    return {
        "retraction_travel_count": travel_count,
        "retraction_ooze_volume_mm3": ooze_mm3,
        "retraction_string_length_mm": string_mm,
        "retraction_ooze_score_pct": ooze_score_pct,
    }


# ---------------------------------------------------------------------------
# 3D Swept Bead Mesh Generator (Three.js BufferGeometry Ready)
# ---------------------------------------------------------------------------


def _build_obround_profile(sides: int) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized cross-section offsets ``(u_right, v_up)`` in [-0.5, 0.5].

    Creates a realistic flattened extruded bead profile: flat bottom & top
    contact zones with rounded left/right flanks.
    """
    k = max(4, int(sides))
    angles = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    # Superellipse (n=2.6) gives flat top/bottom with smooth rounded sidewalls
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    u = 0.5 * np.sign(cos_a) * (np.abs(cos_a) ** 0.78)
    v = 0.5 * np.sign(sin_a) * (np.abs(sin_a) ** 0.72)
    return u.astype(np.float64), v.astype(np.float64)


def _sweep_bead_mesh_3d(
    runs: Sequence[_BeadRun],
    cfg: VirtualPrint3DConfig,
) -> BeadMesh3D:
    """Sweep 3D variable-width/height bead tubes with end-caps & per-vertex defect channels."""
    k_sides = max(4, int(cfg.cross_section_sides))
    u_prof, v_prof = _build_obround_profile(k_sides)
    exag = float(cfg.visual_defect_exaggeration)

    pos_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    ch_contour: list[np.ndarray] = []
    ch_werr: list[np.ndarray] = []
    ch_ring: list[np.ndarray] = []
    ch_vfa: list[np.ndarray] = []
    ch_droop: list[np.ndarray] = []
    ch_layer: list[np.ndarray] = []

    v_offset = 0
    layers_seen: set[int] = set()
    bead_segments = 0

    for run in runs:
        m = len(run.s_mm)
        if m < 2:
            continue
        layers_seen.add(run.layer_idx)
        bead_segments += m - 1

        # Tangent vectors along 3D deposited centerline
        tx = np.gradient(run.x_dep_mm, run.s_mm, edge_order=1)
        ty = np.gradient(run.y_dep_mm, run.s_mm, edge_order=1)
        tz = np.gradient(run.z_dep_mm, run.s_mm, edge_order=1)
        tn = np.maximum(np.sqrt(tx * tx + ty * ty + tz * tz), 1e-9)
        tx /= tn
        ty /= tn
        tz /= tn

        # Right vector R = normalize(T x Z_up) = (ty, -tx, 0) / hypot(tx, ty)
        r_xy = np.maximum(np.hypot(tx, ty), 1e-9)
        rx = ty / r_xy
        ry = -tx / r_xy
        rz = np.zeros_like(rx)

        # Up vector U = R x T
        ux = ry * tz - rz * ty
        uy = rz * tx - rx * tz
        uz = rx * ty - ry * tx
        un = np.maximum(np.sqrt(ux * ux + uy * uy + uz * uz), 1e-9)
        ux /= un
        uy /= un
        uz /= un

        # Surface lateral perturbation (ringing + VFA + seam scar) in mm
        surf_ripple_mm = (run.ringing_um + run.vfa_um + run.seam_bump_um) * 1e-3 * exag
        # Center bead vertically at z_dep - 0.5 * h so top rests near z_dep
        cz = run.z_dep_mm - 0.5 * run.height_mm

        # Vectorized ring vertex generation: shape (m, k_sides, 3)
        w_eff = run.width_mm[:, None] + 2.0 * np.abs(surf_ripple_mm[:, None]) * 0.0
        lat = (u_prof[None, :] * w_eff) + np.sign(u_prof[None, :]) * (
            surf_ripple_mm[:, None] * (np.abs(u_prof[None, :]) * 2.0)
        )
        vert = v_prof[None, :] * run.height_mm[:, None]

        vx = run.x_dep_mm[:, None] + lat * rx[:, None] + vert * ux[:, None]
        vy = run.y_dep_mm[:, None] + lat * ry[:, None] + vert * uy[:, None]
        vz = cz[:, None] + lat * rz[:, None] + vert * uz[:, None]

        ring_verts = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3)

        # End-cap center vertices (start & end) so each bead run is a closed manifold tube
        c_start = np.array([[run.x_dep_mm[0], run.y_dep_mm[0], cz[0]]], dtype=np.float64)
        c_end = np.array([[run.x_dep_mm[-1], run.y_dep_mm[-1], cz[-1]]], dtype=np.float64)
        run_verts = np.vstack([ring_verts, c_start, c_end])

        # Broadcast per-station defect channels across all k_sides vertices + 2 cap centers
        def _expand_ch(arr: np.ndarray) -> np.ndarray:
            body = np.repeat(arr, k_sides)
            return np.concatenate([body, [arr[0], arr[-1]]]).astype(np.float32)

        ch_contour.append(_expand_ch(run.contour_err_um))
        ch_werr.append(_expand_ch(run.width_err_pct))
        ch_ring.append(_expand_ch(run.ringing_um))
        ch_vfa.append(_expand_ch(run.vfa_um))
        ch_droop.append(_expand_ch(run.droop_um))
        ch_layer.append(np.full(len(run_verts), run.layer_idx, dtype=np.int32))
        pos_chunks.append(run_verts)

        # Sidewall quad triangles (vectorized)
        s_idx = np.arange(m - 1, dtype=np.uint32)[:, None]
        c_idx = np.arange(k_sides, dtype=np.uint32)[None, :]
        c_next = (c_idx + 1) % k_sides

        a = v_offset + s_idx * k_sides + c_idx
        b = v_offset + (s_idx + 1) * k_sides + c_idx
        c = v_offset + (s_idx + 1) * k_sides + c_next
        d = v_offset + s_idx * k_sides + c_next

        tri1 = np.stack([a, b, c], axis=-1).reshape(-1, 3)
        tri2 = np.stack([a, c, d], axis=-1).reshape(-1, 3)

        # Start & end cap fan triangles
        start_center = np.uint32(v_offset + m * k_sides)
        end_center = np.uint32(v_offset + m * k_sides + 1)
        ks = np.arange(k_sides, dtype=np.uint32)
        ks_next = (ks + 1) % k_sides
        cap_start = np.stack(
            [np.full(k_sides, start_center, dtype=np.uint32), v_offset + ks_next, v_offset + ks],
            axis=-1,
        )
        end_ring = np.uint32(v_offset + (m - 1) * k_sides)
        cap_end = np.stack(
            [np.full(k_sides, end_center, dtype=np.uint32), end_ring + ks, end_ring + ks_next],
            axis=-1,
        )

        idx_chunks.append(np.vstack([tri1, tri2, cap_start, cap_end]))
        v_offset += len(run_verts)

    if not pos_chunks:
        empty_f32 = np.zeros(0, dtype=np.float32)
        empty_u32 = np.zeros(0, dtype=np.uint32)
        empty_i32 = np.zeros(0, dtype=np.int32)
        return BeadMesh3D(
            positions=empty_f32,
            normals=empty_f32,
            indices=empty_u32,
            contour_error_um=empty_f32,
            bead_width_err_pct=empty_f32,
            ringing_um=empty_f32,
            vfa_um=empty_f32,
            thermal_droop_um=empty_f32,
            layer_indices=empty_i32,
            vertex_count=0,
            triangle_count=0,
            layer_count=0,
            bead_segment_count=0,
            bounds_min_mm=(0.0, 0.0, 0.0),
            bounds_max_mm=(0.0, 0.0, 0.0),
        )

    verts = np.vstack(pos_chunks)  # (N_v, 3) float64
    tris = np.vstack(idx_chunks)  # (N_t, 3) uint32

    # Compute smooth area-weighted vertex normals
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    v_norm = np.zeros_like(verts)
    np.add.at(v_norm, tris[:, 0], face_n)
    np.add.at(v_norm, tris[:, 1], face_n)
    np.add.at(v_norm, tris[:, 2], face_n)
    norms = np.linalg.norm(v_norm, axis=1, keepdims=True)
    bad = norms[:, 0] < 1e-12
    norms[bad] = 1.0
    v_norm /= norms
    v_norm[bad] = np.array([0.0, 0.0, 1.0])

    bmin = tuple(float(c) for c in np.min(verts, axis=0))
    bmax = tuple(float(c) for c in np.max(verts, axis=0))

    return BeadMesh3D(
        positions=verts.astype(np.float32).reshape(-1),
        normals=v_norm.astype(np.float32).reshape(-1),
        indices=tris.astype(np.uint32).reshape(-1),
        contour_error_um=np.concatenate(ch_contour),
        bead_width_err_pct=np.concatenate(ch_werr),
        ringing_um=np.concatenate(ch_ring),
        vfa_um=np.concatenate(ch_vfa),
        thermal_droop_um=np.concatenate(ch_droop),
        layer_indices=np.concatenate(ch_layer),
        vertex_count=int(len(verts)),
        triangle_count=int(len(tris)),
        layer_count=len(layers_seen),
        bead_segment_count=int(bead_segments),
        bounds_min_mm=(bmin[0], bmin[1], bmin[2]),
        bounds_max_mm=(bmax[0], bmax[1], bmax[2]),
    )


# ---------------------------------------------------------------------------
# STL & PLY Exporters (Zero External Dependencies)
# ---------------------------------------------------------------------------


def export_bead_mesh_stl(
    mesh: BeadMesh3D,
    path: str | pathlib.Path | None = None,
    *,
    binary: bool = True,
    solid_name: str = "printsim_virtual_print_3d",
) -> bytes | str:
    """Export a ``BeadMesh3D`` to binary (default) or ASCII STL."""
    verts = mesh.positions.reshape(-1, 3).astype(np.float64)
    tris = mesh.indices.reshape(-1, 3)
    n_tris = len(tris)

    if n_tris > 0:
        v0 = verts[tris[:, 0]]
        v1 = verts[tris[:, 1]]
        v2 = verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), np.array([0.0, 0.0, 1.0]))
    else:
        v0 = v1 = v2 = fn = np.zeros((0, 3), dtype=np.float64)

    if binary:
        header = f"PrintSim VirtualPrint3D STL ({n_tris} tris)".encode("ascii", errors="ignore")[:80]
        header = header.ljust(80, b"\x00")
        chunks = [header, struct.pack("<I", n_tris)]
        if n_tris > 0:
            # Structured array for fast, exact 50-byte binary STL triangle packing
            tri_dtype = np.dtype(
                [
                    ("n", "<f4", (3,)),
                    ("v0", "<f4", (3,)),
                    ("v1", "<f4", (3,)),
                    ("v2", "<f4", (3,)),
                    ("attr", "<u2"),
                ]
            )
            buf = np.empty(n_tris, dtype=tri_dtype)
            buf["n"] = fn.astype(np.float32)
            buf["v0"] = v0.astype(np.float32)
            buf["v1"] = v1.astype(np.float32)
            buf["v2"] = v2.astype(np.float32)
            buf["attr"] = 0
            chunks.append(buf.tobytes())
        raw = b"".join(chunks)
        if path is not None:
            pathlib.Path(path).write_bytes(raw)
        return raw

    lines = [f"solid {solid_name}"]
    for i in range(n_tris):
        n_i = fn[i]
        a_i, b_i, c_i = v0[i], v1[i], v2[i]
        lines.append(f"  facet normal {n_i[0]:.6e} {n_i[1]:.6e} {n_i[2]:.6e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {a_i[0]:.6e} {a_i[1]:.6e} {a_i[2]:.6e}")
        lines.append(f"      vertex {b_i[0]:.6e} {b_i[1]:.6e} {b_i[2]:.6e}")
        lines.append(f"      vertex {c_i[0]:.6e} {c_i[1]:.6e} {c_i[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}\n")
    text = "\n".join(lines)
    if path is not None:
        pathlib.Path(path).write_text(text, encoding="utf-8")
    return text


def export_bead_mesh_ply(
    mesh: BeadMesh3D,
    path: str | pathlib.Path | None = None,
    *,
    binary: bool = False,
    include_defect_channels: bool = True,
) -> bytes | str:
    """Export a ``BeadMesh3D`` to ASCII or binary little-endian PLY with per-vertex defect properties."""
    verts = mesh.positions.reshape(-1, 3)
    norms = mesh.normals.reshape(-1, 3)
    tris = mesh.indices.reshape(-1, 3)
    n_verts = len(verts)
    n_tris = len(tris)

    fmt_line = "format binary_little_endian 1.0" if binary else "format ascii 1.0"
    header_lines = [
        "ply",
        fmt_line,
        "comment Generated by PrintSim VirtualPrint3D",
        f"element vertex {n_verts}",
        "property float x",
        "property float y",
        "property float z",
        "property float nx",
        "property float ny",
        "property float nz",
    ]
    if include_defect_channels:
        for ch_name in DEFECT_CHANNEL_NAMES:
            header_lines.append(f"property float {ch_name}")
    header_lines.extend(
        [
            f"element face {n_tris}",
            "property list uchar int vertex_indices",
            "end_header\n",
        ]
    )
    header_str = "\n".join(header_lines)

    if binary:
        chunks = [header_str.encode("ascii")]
        if n_verts > 0:
            cols: list[np.ndarray] = [
                verts[:, 0],
                verts[:, 1],
                verts[:, 2],
                norms[:, 0],
                norms[:, 1],
                norms[:, 2],
            ]
            if include_defect_channels:
                cols.extend(
                    [
                        mesh.contour_error_um,
                        mesh.bead_width_err_pct,
                        mesh.ringing_um,
                        mesh.vfa_um,
                        mesh.thermal_droop_um,
                    ]
                )
            v_mat = np.column_stack(cols).astype("<f4")
            chunks.append(np.ascontiguousarray(v_mat).tobytes())
        if n_tris > 0:
            f_dtype = np.dtype([("cnt", "u1"), ("idx", "<i4", (3,))])
            f_buf = np.empty(n_tris, dtype=f_dtype)
            f_buf["cnt"] = 3
            f_buf["idx"] = tris.astype(np.int32)
            chunks.append(f_buf.tobytes())
        raw = b"".join(chunks)
        if path is not None:
            pathlib.Path(path).write_bytes(raw)
        return raw

    lines = [header_str.rstrip("\n")]
    for i in range(n_verts):
        base = (
            f"{verts[i, 0]:.5f} {verts[i, 1]:.5f} {verts[i, 2]:.5f} "
            f"{norms[i, 0]:.5f} {norms[i, 1]:.5f} {norms[i, 2]:.5f}"
        )
        if include_defect_channels:
            base += (
                f" {mesh.contour_error_um[i]:.3f} {mesh.bead_width_err_pct[i]:.3f}"
                f" {mesh.ringing_um[i]:.3f} {mesh.vfa_um[i]:.3f} {mesh.thermal_droop_um[i]:.3f}"
            )
        lines.append(base)
    for i in range(n_tris):
        lines.append(f"3 {int(tris[i, 0])} {int(tris[i, 1])} {int(tris[i, 2])}")
    text = "\n".join(lines) + "\n"
    if path is not None:
        pathlib.Path(path).write_text(text, encoding="utf-8")
    return text


# ---------------------------------------------------------------------------
# Scorecard Grading Engine
# ---------------------------------------------------------------------------


def _build_metrology_scorecard(
    runs: Sequence[_BeadRun],
    traj: NozzleTrajectory3D,
    cpap_duty: np.ndarray,
    v_xy_act_mm_s: np.ndarray,
    p_chamber_pa: np.ndarray,
    run_stats: dict[str, Any],
    cfg: VirtualPrint3DConfig,
    thresholds: MetrologyThresholds,
    has_deposition: bool,
) -> VirtualMetrologyScorecard:
    """Assemble all 7 virtual metrology categories, pass/fail gates, and aggregate score."""
    dim = _evaluate_od_id_dimensional_metrology(runs, traj, cfg)
    vfa = _evaluate_vfa_spectrum(runs)
    ooze = _evaluate_retraction_ooze_si(traj, p_chamber_pa, cfg)

    # Overhang / bridge droop & uncooled distance
    is_ovh = np.array(
        [lbl.lower() in ("bridge", "overhang") for lbl in traj.feature_labels],
        dtype=bool,
    ) & (~traj.is_travel)
    dt_arr = np.diff(traj.t_s, prepend=traj.t_s[0])
    dt_arr = np.where(dt_arr > 0.0, dt_arr, 0.0)
    uncooled_bridge_mm = float(
        np.sum((v_xy_act_mm_s * dt_arr)[is_ovh & (cpap_duty < cfg.cpap_cooling_ready_duty)])
    )
    ovh_droops = [r.droop_um for r in runs if r.feature.lower() in ("bridge", "overhang")]
    if ovh_droops:
        all_droop = np.concatenate(ovh_droops)
        droop_max_um = float(np.max(all_droop))
        droop_mean_um = float(np.mean(all_droop))
    else:
        droop_max_um = 0.0
        droop_mean_um = 0.0

    # Aggregate bead width & contour error across all runs
    if runs:
        all_werr = np.concatenate([np.abs(r.width_err_pct) for r in runs])
        all_cerr = np.concatenate([r.contour_err_um for r in runs])
        bead_width_err_p95_pct = float(np.percentile(all_werr, 95))
        contour_rms_um = float(np.sqrt(np.mean(all_cerr ** 2)))
        contour_max_um = float(np.max(all_cerr))
    else:
        bead_width_err_p95_pct = 0.0
        contour_rms_um = 0.0
        contour_max_um = 0.0

    # Build explicit pass/fail gates
    gate_specs: list[tuple[str, str, float, float, str]] = [
        ("OD Dimensional Error", "od_abs_error_um", dim["od_abs_error_um"], thresholds.max_od_abs_error_um, "um"),
        ("ID Hole Dimensional Error", "id_hole_abs_error_um", dim["id_hole_abs_error_um"], thresholds.max_id_hole_abs_error_um, "um"),
        ("Corner Overshoot", "corner_overshoot_um", float(run_stats["corner_overshoot_um"]), thresholds.max_corner_overshoot_um, "um"),
        ("Corner Rounding", "corner_rounding_um", float(run_stats["corner_rounding_um"]), thresholds.max_corner_rounding_um, "um"),
        ("Ringing Peak", "ringing_peak_um", float(run_stats["ringing_peak_um"]), thresholds.max_ringing_peak_um, "um"),
        ("Ringing Decay Distance", "ringing_decay_distance_mm", float(run_stats["ringing_decay_distance_mm"]), thresholds.max_ringing_decay_distance_mm, "mm"),
        ("VFA Surface RMS", "vfa_rms_um", vfa["vfa_rms_um"], thresholds.max_vfa_rms_um, "um"),
        ("VFA Surface Peak", "vfa_peak_um", vfa["vfa_peak_um"], thresholds.max_vfa_peak_um, "um"),
        ("Z-Seam Scar Height", "z_seam_scar_height_um", float(run_stats["z_seam_scar_height_um"]), thresholds.max_z_seam_scar_height_um, "um"),
        ("Overhang Droop", "overhang_droop_max_um", droop_max_um, thresholds.max_overhang_droop_um, "um"),
        ("Retraction Ooze Volume", "retraction_ooze_volume_mm3", float(ooze["retraction_ooze_volume_mm3"]), thresholds.max_retraction_ooze_volume_mm3, "mm3"),
        ("Retraction String Length", "retraction_string_length_mm", float(ooze["retraction_string_length_mm"]), thresholds.max_retraction_string_length_mm, "mm"),
        ("Bead Width Error P95", "bead_width_err_p95_pct", bead_width_err_p95_pct, thresholds.max_bead_width_err_p95_pct, "pct"),
    ]

    gates: list[MetrologyGate] = []
    score_terms: list[float] = []
    # Absent features are not zero-error observations. A specified dimension
    # makes its feature mandatory, even with very permissive error thresholds.
    required = {"od_abs_error_um": traj.nominal_od_mm is not None,
                "id_hole_abs_error_um": traj.nominal_id_hole_mm is not None}
    available = {
        "od_abs_error_um": dim["has_outer"],
        "id_hole_abs_error_um": dim["has_hole"],
        "corner_": run_stats["corner_count"],
        "ringing_": run_stats["corner_count"],
        "z_seam_": run_stats["z_seam_count"],
        "overhang_": bool(ovh_droops),
        "retraction_": ooze["retraction_travel_count"],
    }
    for name, key, val, lim, unit in gate_specs:
        if not has_deposition:
            break
        if any(key.startswith(prefix) and not present for prefix, present in available.items()):
            if required.get(key):
                gates.append(MetrologyGate(name + " (missing)", key, val, lim, unit, False, -100.0))
                score_terms.append(0.0)
            continue
        lim_safe = max(float(lim), 1e-9)
        passed = float(val) <= lim_safe
        margin_pct = 100.0 * (lim_safe - float(val)) / lim_safe
        gates.append(
            MetrologyGate(
                name=name,
                metric_key=key,
                measured_value=float(val),
                limit_value=lim_safe,
                unit=unit,
                passed=passed,
                margin_pct=margin_pct,
            )
        )
        # Smooth 0..100 score per gate: 100 at 0 error, 70 at limit, decays linearly to 0 at 2.5x limit
        ratio = float(val) / lim_safe
        if ratio <= 1.0:
            term = 100.0 - 30.0 * ratio
        else:
            term = max(0.0, 70.0 * (1.0 - (ratio - 1.0) / 1.5))
        score_terms.append(term)

    if not has_deposition:
        gates.append(MetrologyGate("No measurable deposition", "missing_deposition", 1, 0, "count", False, -100.0))
    failed = [g.metric_key for g in gates if not g.passed]
    overall_score = float(np.mean(score_terms)) if score_terms else 0.0

    return VirtualMetrologyScorecard(
        od_nominal_mm=dim["od_nominal_mm"],
        od_measured_mm=dim["od_measured_mm"],
        od_error_um=dim["od_error_um"],
        od_abs_error_um=dim["od_abs_error_um"],
        id_hole_nominal_mm=dim["id_hole_nominal_mm"],
        id_hole_measured_mm=dim["id_hole_measured_mm"],
        id_hole_error_um=dim["id_hole_error_um"],
        id_hole_abs_error_um=dim["id_hole_abs_error_um"],
        corner_count=int(run_stats["corner_count"]),
        corner_overshoot_um=float(run_stats["corner_overshoot_um"]),
        corner_rounding_um=float(run_stats["corner_rounding_um"]),
        corner_max_error_um=float(run_stats["corner_max_error_um"]),
        ringing_peak_um=float(run_stats["ringing_peak_um"]),
        ringing_rms_um=float(run_stats["ringing_rms_um"]),
        ringing_decay_distance_mm=float(run_stats["ringing_decay_distance_mm"]),
        ringing_dominant_freq_hz=float(run_stats["ringing_dominant_freq_hz"]),
        vfa_rms_um=vfa["vfa_rms_um"],
        vfa_peak_um=vfa["vfa_peak_um"],
        vfa_dominant_pitch_mm=vfa["vfa_dominant_pitch_mm"],
        vfa_dominant_freq_hz=vfa["vfa_dominant_freq_hz"],
        z_seam_count=int(run_stats["z_seam_count"]),
        z_seam_scar_height_um=float(run_stats["z_seam_scar_height_um"]),
        overhang_droop_max_um=droop_max_um,
        overhang_droop_mean_um=droop_mean_um,
        uncooled_bridge_mm=uncooled_bridge_mm,
        retraction_travel_count=int(ooze["retraction_travel_count"]),
        retraction_ooze_volume_mm3=float(ooze["retraction_ooze_volume_mm3"]),
        retraction_string_length_mm=float(ooze["retraction_string_length_mm"]),
        retraction_ooze_score_pct=float(ooze["retraction_ooze_score_pct"]),
        bead_width_err_p95_pct=bead_width_err_p95_pct,
        contour_error_rms_um=contour_rms_um,
        contour_error_max_um=contour_max_um,
        gates=gates,
        passed=len(failed) == 0,
        failed_gates=failed,
        overall_score_pct=overall_score,
    )


# ---------------------------------------------------------------------------
# Public Entry Points & Builders
# ---------------------------------------------------------------------------


def build_virtual_print_3d_from_trajectory(
    trajectory: NozzleTrajectory3D,
    params: PlantParams | None = None,
    *,
    config: VirtualPrint3DConfig | None = None,
    thresholds: MetrologyThresholds | None = None,
) -> VirtualPrint3DResult:
    """Sweep 3D variable-width/height beads and compute the virtual metrology scorecard."""
    cfg = dataclasses.replace(config) if config is not None else VirtualPrint3DConfig()
    if params is not None:
        cfg.rotation_distance_mm = float(params.rotation_distance_mm)
    thresh = thresholds or MetrologyThresholds()

    n = len(trajectory.t_s)
    if n > 1:
        dt_grad = np.maximum(np.gradient(trajectory.t_s), 1e-6)
        v_xy_cmd = np.hypot(
            np.gradient(trajectory.x_cmd_mm) / dt_grad,
            np.gradient(trajectory.y_cmd_mm) / dt_grad,
        )
        v_xy_act = np.hypot(
            np.gradient(trajectory.x_act_mm) / dt_grad,
            np.gradient(trajectory.y_act_mm) / dt_grad,
        )
    else:
        v_xy_cmd = np.zeros(n, dtype=np.float64)
        v_xy_act = np.zeros(n, dtype=np.float64)

    q_act_mm3_s, p_chamber_pa, bead_w_mm, bead_h_mm, bead_w_err_pct = _solve_viscoelastic_melt_flow_si(
        trajectory.t_s,
        trajectory.q_cmd_mm3_s,
        v_xy_cmd,
        v_xy_act,
        trajectory.is_travel,
        cfg,
        q_act_override_mm3_s=trajectory.q_act_mm3_s,
    )
    deposited = np.where(trajectory.is_travel, 0.0, np.maximum(q_act_mm3_s, 0.0))
    deposited_volume_mm3 = float(np.dot(deposited[1:], np.diff(trajectory.t_s)))

    cpap_duty = (
        np.clip(trajectory.cpap_duty, 0.0, 1.0)
        if trajectory.cpap_duty is not None
        else _solve_cpap_duty_si(trajectory.t_s, trajectory.feature_labels, cfg)
    )
    hotend_temp_c = (
        trajectory.hotend_temp_c
        if trajectory.hotend_temp_c is not None
        else np.full(n, float(cfg.hotend_temp_c), dtype=np.float64)
    )

    x_dep_mm, y_dep_mm, z_dep_mm, droop_um = _solve_thermal_shrinkage_and_droop_si(
        trajectory.x_act_mm,
        trajectory.y_act_mm,
        trajectory.z_act_mm,
        trajectory.layer_idx,
        trajectory.is_travel,
        trajectory.feature_labels,
        cpap_duty,
        hotend_temp_c,
        cfg,
    )

    runs, run_stats = _extract_continuous_runs(
        trajectory,
        x_dep_mm,
        y_dep_mm,
        z_dep_mm,
        bead_w_mm,
        bead_h_mm,
        bead_w_err_pct,
        droop_um,
        v_xy_act,
        cfg,
    )

    mesh = _sweep_bead_mesh_3d(runs, cfg)
    scorecard = _build_metrology_scorecard(
        runs,
        trajectory,
        cpap_duty,
        v_xy_act,
        p_chamber_pa,
        run_stats,
        cfg,
        thresh,
        has_deposition=mesh.triangle_count > 0 and deposited_volume_mm3 > 0.0,
    )

    # Compact per-layer summaries
    layer_map: dict[int, list[_BeadRun]] = {}
    for r in runs:
        layer_map.setdefault(r.layer_idx, []).append(r)
    layer_summaries: list[dict[str, Any]] = []
    for l_idx in sorted(layer_map):
        l_runs = layer_map[l_idx]
        layer_summaries.append(
            {
                "layer_idx": int(l_idx),
                "z_mm": round(float(np.mean([np.mean(r.z_dep_mm) for r in l_runs])), 4),
                "bead_length_mm": round(float(sum(float(r.s_mm[-1]) for r in l_runs)), 3),
                "mean_width_mm": round(float(np.mean(np.concatenate([r.width_mm for r in l_runs]))), 4),
                "max_contour_error_um": round(
                    float(max(float(np.max(r.contour_err_um)) for r in l_runs)), 3
                ),
                "max_thermal_droop_um": round(
                    float(max(float(np.max(r.droop_um)) for r in l_runs)), 3
                ),
            }
        )

    return VirtualPrint3DResult(
        printer_name=params.name if params is not None else trajectory.printer_name,
        source=trajectory.source,
        config=cfg,
        mesh=mesh,
        scorecard=scorecard,
        layer_summaries=layer_summaries,
    )


def build_virtual_print_3d_from_sim2d(
    sim_2d: Sim2DResult,
    params: PlantParams,
    *,
    digital_twin: DigitalTwinResult | None = None,
    layers: int = 1,
    layer_height_mm: float | None = None,
    use_cpap_lookahead: bool = False,
    pa_mode: str = "recipr",
    config: VirtualPrint3DConfig | None = None,
    thresholds: MetrologyThresholds | None = None,
) -> VirtualPrint3DResult:
    """Build a 3D deposited-bead part & metrology scorecard from a 2D CoreXY SIL run."""
    cfg = dataclasses.replace(config) if config is not None else VirtualPrint3DConfig()
    if layer_height_mm is not None:
        cfg.layer_height_mm = float(layer_height_mm)
    cfg.pa_mode = pa_mode
    cfg.rotation_distance_mm = float(params.rotation_distance_mm)
    if use_cpap_lookahead and cfg.cpap_lookahead_ms <= 0.0:
        cfg.cpap_lookahead_ms = cfg.cpap_spinup_ms

    n_orig = len(sim_2d.t_s)
    dt_orig = float(sim_2d.t_s[1] - sim_2d.t_s[0]) if n_orig > 1 else 4e-5
    stride = max(1, int(round(2e-4 / max(dt_orig, 1e-6))))

    t_base = sim_2d.t_s[::stride].astype(np.float64)
    xc_base = sim_2d.x_cmd_mm[::stride].astype(np.float64)
    yc_base = sim_2d.y_cmd_mm[::stride].astype(np.float64)
    xa_base = sim_2d.x_act_mm[::stride].astype(np.float64)
    ya_base = sim_2d.y_act_mm[::stride].astype(np.float64)
    fidx_base = sim_2d.feature_idx[::stride]

    lead_s = _infer_lead_time_s(sim_2d)
    v_e_cmd, _, move_idx_base = _reconstruct_extrusion_and_move_index(t_base, sim_2d.moves, lead_s)
    a_fil_mm2 = 0.25 * math.pi * (cfg.filament_diameter_mm ** 2)
    q_cmd_base = a_fil_mm2 * np.maximum(0.0, v_e_cmd)

    feat_labels_base = [
        sim_2d.feature_names[int(fi)] if 0 <= int(fi) < len(sim_2d.feature_names) else "default"
        for fi in fidx_base
    ]
    is_travel_base = np.array(
        [
            (q_cmd_base[i] <= 0.05) or (feat_labels_base[i].lower() == "travel")
            for i in range(len(t_base))
        ],
        dtype=bool,
    )

    q_act_base: np.ndarray | None = None
    cpap_base: np.ndarray | None = None
    temp_base: np.ndarray | None = None
    if digital_twin is not None and len(digital_twin.t_s) >= 2:
        q_src = digital_twin.q_recipr_mm3_s if pa_mode == "recipr" else digital_twin.q_linear_mm3_s
        q_act_base = np.interp(t_base, digital_twin.t_s, q_src)
        cpap_src = digital_twin.cpap_duty_lookahead if use_cpap_lookahead else digital_twin.cpap_duty_stock
        cpap_base = np.interp(t_base, digital_twin.t_s, cpap_src)
        temp_base = np.interp(t_base, digital_twin.t_s, digital_twin.t_block_mpc_c)

    # Stack N layers cleanly in time and Z
    n_layers = max(1, int(layers))
    t_dur = float(t_base[-1] - t_base[0]) + 0.005 if len(t_base) > 1 else 0.1
    lh = float(cfg.layer_height_mm)

    t_parts: list[np.ndarray] = []
    xc_parts: list[np.ndarray] = []
    yc_parts: list[np.ndarray] = []
    zc_parts: list[np.ndarray] = []
    xa_parts: list[np.ndarray] = []
    ya_parts: list[np.ndarray] = []
    za_parts: list[np.ndarray] = []
    qc_parts: list[np.ndarray] = []
    qa_parts: list[np.ndarray] = []
    cp_parts: list[np.ndarray] = []
    tp_parts: list[np.ndarray] = []
    li_parts: list[np.ndarray] = []
    tr_parts: list[np.ndarray] = []
    mi_parts: list[np.ndarray] = []
    fl_all: list[str] = []

    for l_idx in range(n_layers):
        z_mm = (l_idx + 1) * lh
        t_parts.append(t_base + l_idx * t_dur)
        xc_parts.append(xc_base)
        yc_parts.append(yc_base)
        zc_parts.append(np.full(len(t_base), z_mm, dtype=np.float64))
        xa_parts.append(xa_base)
        ya_parts.append(ya_base)
        za_parts.append(np.full(len(t_base), z_mm, dtype=np.float64))
        qc_parts.append(q_cmd_base)
        if q_act_base is not None:
            qa_parts.append(q_act_base)
        if cpap_base is not None:
            cp_parts.append(cpap_base)
        if temp_base is not None:
            tp_parts.append(temp_base)
        li_parts.append(np.full(len(t_base), l_idx, dtype=np.int32))
        tr_parts.append(is_travel_base)
        mi_parts.append(move_idx_base)
        fl_all.extend(feat_labels_base)

    traj = NozzleTrajectory3D(
        t_s=np.concatenate(t_parts),
        x_cmd_mm=np.concatenate(xc_parts),
        y_cmd_mm=np.concatenate(yc_parts),
        z_cmd_mm=np.concatenate(zc_parts),
        x_act_mm=np.concatenate(xa_parts),
        y_act_mm=np.concatenate(ya_parts),
        z_act_mm=np.concatenate(za_parts),
        q_cmd_mm3_s=np.concatenate(qc_parts),
        q_act_mm3_s=np.concatenate(qa_parts) if qa_parts else None,
        cpap_duty=np.concatenate(cp_parts) if cp_parts else None,
        hotend_temp_c=np.concatenate(tp_parts) if tp_parts else None,
        feature_labels=fl_all,
        layer_idx=np.concatenate(li_parts),
        is_travel=np.concatenate(tr_parts),
        move_idx=np.concatenate(mi_parts),
        printer_name=params.name,
        source=sim_2d.source,
    )
    return build_virtual_print_3d_from_trajectory(
        traj,
        params,
        config=cfg,
        thresholds=thresholds,
    )


def _project_points_to_nominal_segments(
    xa: np.ndarray,
    ya: np.ndarray,
    za: np.ndarray,
    is_travel: np.ndarray,
    nominal_segments: Sequence[tuple[float, float, float, float, float, str]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Project actual extruded points onto closest same-layer nominal CAD G-code segments."""
    n = len(xa)
    xc = xa.copy()
    yc = ya.copy()
    labels = ["travel" if bool(is_travel[i]) else "outer_wall" for i in range(n)]
    if n == 0 or not nominal_segments:
        return xc, yc, labels

    seg_x0 = np.array([s[0] for s in nominal_segments], dtype=np.float64)
    seg_y0 = np.array([s[1] for s in nominal_segments], dtype=np.float64)
    seg_x1 = np.array([s[2] for s in nominal_segments], dtype=np.float64)
    seg_y1 = np.array([s[3] for s in nominal_segments], dtype=np.float64)
    seg_z = np.array([s[4] for s in nominal_segments], dtype=np.float64)
    seg_feat = [str(s[5]) for s in nominal_segments]
    dx = seg_x1 - seg_x0
    dy = seg_y1 - seg_y0
    len2 = np.maximum(dx * dx + dy * dy, 1e-12)

    active_idx = np.flatnonzero(~is_travel)
    if len(active_idx) == 0:
        return xc, yc, labels

    # Process in chunks to keep memory tiny even on long prints
    best_seg = np.full(len(active_idx), -1, dtype=np.int32)
    chunk = 1024
    for start in range(0, len(active_idx), chunk):
        idx = active_idx[start : start + chunk]
        px = xa[idx][:, None]
        py = ya[idx][:, None]
        pz = za[idx][:, None]
        t_proj = np.clip(((px - seg_x0[None, :]) * dx[None, :] + (py - seg_y0[None, :]) * dy[None, :]) / len2[None, :], 0.0, 1.0)
        qx = seg_x0[None, :] + t_proj * dx[None, :]
        qy = seg_y0[None, :] + t_proj * dy[None, :]
        # Prefer segments on the same layer via strong Z penalty
        d2 = (px - qx) ** 2 + (py - qy) ** 2 + 1e4 * (pz - seg_z[None, :]) ** 2
        best = np.argmin(d2, axis=1)
        best_seg[start : start + len(idx)] = best
        row_arange = np.arange(len(idx))
        xc[idx] = qx[row_arange, best]
        yc[idx] = qy[row_arange, best]
        for k, sample_i in enumerate(idx):
            labels[int(sample_i)] = seg_feat[int(best[k])]

    # Preserve exact sharp CAD vertices where consecutive samples cross from segment p to c
    for k in range(1, len(active_idx)):
        if active_idx[k] != active_idx[k - 1] + 1:
            continue
        sp = int(best_seg[k - 1])
        sc = int(best_seg[k])
        if sp == sc or sp < 0 or sc < 0:
            continue
        if math.hypot(float(seg_x1[sp] - seg_x0[sc]), float(seg_y1[sp] - seg_y0[sc])) < 0.05:
            lp = math.hypot(float(dx[sp]), float(dy[sp]))
            lc = math.hypot(float(dx[sc]), float(dy[sc]))
            if lp > 1e-4 and lc > 1e-4:
                cos_ang = (float(dx[sp]) * float(dx[sc]) + float(dy[sp]) * float(dy[sc])) / (lp * lc)
                if cos_ang < 0.85:  # turn angle > ~31 deg -> snap reference vertex to exact CAD corner
                    i_snap = int(active_idx[k])
                    xc[i_snap] = float(seg_x1[sp])
                    yc[i_snap] = float(seg_y1[sp])
    return xc, yc, labels


def build_virtual_print_3d_from_wire(
    wire_result: WireToPlantResult,
    params: PlantParams,
    *,
    layer_height_mm: float = 0.20,
    config: VirtualPrint3DConfig | None = None,
    thresholds: MetrologyThresholds | None = None,
    xy_offset_mm: tuple[float, float] = (0.0, 0.0),
    z_offset_mm: float | None = None,
    nominal_segments: Sequence[tuple[float, float, float, float, float, str]] | None = None,
    nominal_od_mm: float | None = None,
    nominal_id_hole_mm: float | None = None,
) -> VirtualPrint3DResult:
    """Build a 3D deposited-bead part & virtual metrology scorecard from a ``WireToPlantResult``."""
    cfg = dataclasses.replace(config) if config is not None else VirtualPrint3DConfig()
    cfg.layer_height_mm = float(layer_height_mm)
    cfg.rotation_distance_mm = float(params.rotation_distance_mm)

    n_orig = len(wire_result.t_s)
    dt_orig = float(wire_result.t_s[1] - wire_result.t_s[0]) if n_orig > 1 else 4e-5
    stride = max(1, int(round(2e-4 / max(dt_orig, 1e-6))))

    ox, oy = float(xy_offset_mm[0]), float(xy_offset_mm[1])
    t_s = wire_result.t_s[::stride].astype(np.float64)
    xc = wire_result.x_cmd_mm[::stride].astype(np.float64) + ox
    yc = wire_result.y_cmd_mm[::stride].astype(np.float64) + oy
    xa = wire_result.x_act_mm[::stride].astype(np.float64) + ox
    ya = wire_result.y_act_mm[::stride].astype(np.float64) + oy
    n = len(t_s)

    dt_step = np.diff(t_s, prepend=t_s[0])
    pos_dt = dt_step[dt_step > 1e-9]
    dt_med = float(np.median(pos_dt)) if len(pos_dt) > 0 else 2e-4
    dt_step = np.where(dt_step > 1e-9, dt_step, dt_med)
    dt_g = np.maximum(np.gradient(t_s), 1e-6) if n > 1 else np.ones(n)
    v_xy_act_est = np.hypot(np.gradient(xa) / dt_g, np.gradient(ya) / dt_g) if n > 1 else np.zeros(n)
    a_fil_mm2 = 0.25 * math.pi * (cfg.filament_diameter_mm ** 2)
    e_vel_signed: np.ndarray | None = None
    if wire_result.e_cmd_mm is not None and len(wire_result.e_cmd_mm) == n_orig and n > 1:
        # Exact block-averaged extruder velocity from cumulative E position (zero pulse aliasing!)
        e_sub = wire_result.e_cmd_mm[::stride].astype(np.float64)
        e_vel_signed = np.diff(e_sub, prepend=e_sub[0]) / dt_step
    elif wire_result.e_vel_mm_s is not None and len(wire_result.e_vel_mm_s) == n_orig:
        e_vel_signed = wire_result.e_vel_mm_s[::stride].astype(np.float64)

    z0 = cfg.layer_height_mm if z_offset_mm is None else float(z_offset_mm)
    if wire_result.z_cmd_mm is not None and len(wire_result.z_cmd_mm) == n_orig:
        zc_raw = wire_result.z_cmd_mm[::stride].astype(np.float64)
        z_shift = 0.0
        if z_offset_mm is None and e_vel_signed is not None:
            active_e = (e_vel_signed > 0.05) & (v_xy_act_est > 0.5)
            if np.any(active_e):
                z_active_min = float(np.min(zc_raw[active_e]))
                if z_active_min < -0.05:
                    # G28 homing accumulated a negative wire-step Z offset
                    # because host set_position(0) does not zero wire steps.
                    z_shift = -z_active_min
        zc = zc_raw + z_shift + z0
        za = zc.copy()
        layer_idx = np.maximum(0, np.round((zc - z0) / max(cfg.layer_height_mm, 1e-4)).astype(np.int32))
    else:
        zc = np.full(n, z0, dtype=np.float64)
        za = np.full(n, z0, dtype=np.float64)
        layer_idx = np.zeros(n, dtype=np.int32)

    if e_vel_signed is not None:
        # Track physical retraction backlash deficit (mm) along the entire wire stream so
        # stationary unretracts refill the exact retracted volume without being confused with
        # active PA pressure-priming impulses (e.g. power_law PA at move start).
        is_retract = (e_vel_signed < -1.0) & (v_xy_act_est < 8.0)
        is_unretract = np.zeros(n, dtype=bool)
        # Pre-pass: mark exact unretract samples that are refilling a prior stationary retraction
        # while XY is stationary / finishing post-travel settling.
        ret_bal_mm = 0.0
        for idx_r in range(n):
            dt_r = float(dt_step[idx_r]) if idx_r > 0 else dt_med
            ev_r = float(e_vel_signed[idx_r])
            if is_retract[idx_r]:
                ret_bal_mm = min(8.0, ret_bal_mm + max(0.0, -ev_r * dt_r))
            elif ret_bal_mm > 1e-4 and ev_r > 0.0 and float(v_xy_act_est[idx_r]) < 15.0:
                is_unretract[idx_r] = True
                ret_bal_mm = max(0.0, ret_bal_mm - ev_r * dt_r)
            elif float(v_xy_act_est[idx_r]) >= 15.0 and ev_r > 0.0:
                # Moving extrusion run resumed; clear any minor residual balance
                ret_bal_mm = max(0.0, ret_bal_mm - ev_r * dt_r)
        # Exclude stationary prime/retract/unretract moves from bead deposition flow
        q_cmd = np.where(
            (v_xy_act_est >= 1.5) & (~is_retract) & (~is_unretract),
            a_fil_mm2 * np.maximum(0.0, e_vel_signed),
            0.0,
        )
    else:
        # A position trace alone has no evidence of extrusion.
        q_cmd = np.zeros(n, dtype=np.float64)
        is_retract = np.zeros(n, dtype=bool)
        is_unretract = np.zeros(n, dtype=bool)

    cpap = (
        np.interp(t_s, wire_result.t_thermal_s, wire_result.cpap_effective_duty)
        if len(wire_result.t_thermal_s) >= 2
        else None
    )
    t_blk = (
        np.interp(t_s, wire_result.t_thermal_s, wire_result.t_block_c)
        if len(wire_result.t_thermal_s) >= 2
        else None
    )
    is_travel = (q_cmd <= 0.05) | (v_xy_act_est < 1.5) | is_retract | is_unretract
    # A short motor stop or reversal can be either travel or pressure relief.
    # Restore the latter only along a known continuous extrusion path.
    if nominal_segments and n > 4:
        max_gap_pts = max(1, int(round(0.120 / max(dt_med, 1e-5))))
        i = 0
        while i < n:
            if is_travel[i]:
                j = i
                while j < n and is_travel[j]:
                    j += 1
                if (
                    i > 0
                    and j < n
                    and (j - i) <= max_gap_pts
                    and layer_idx[i - 1] == layer_idx[j]
                    and not np.any(is_retract[i:j])
                    and not np.any(is_unretract[i:j])
                    and float(np.min(v_xy_act_est[i:j])) >= 0.5
                    and math.hypot(float(xa[j] - xa[i - 1]), float(ya[j] - ya[i - 1])) < 6.0
                ):
                    same_layer = [s for s in nominal_segments if abs(s[4] - zc[i]) < cfg.layer_height_mm / 2]
                    if same_layer:
                        px, py, _ = _project_points_to_nominal_segments(
                            xc[i:j], yc[i:j], zc[i:j], np.zeros(j - i, dtype=bool), same_layer,
                        )
                        if np.all(np.hypot(px - xc[i:j], py - yc[i:j]) <= cfg.line_width_mm):
                            is_travel[i:j] = False
                i = j
            else:
                i += 1
    # When real firmware e_vel (with Kalico's live PA baked in) is present, integrate PrintSim's
    # physical compliant-filament + Ostwald-de Waele shear-thinning power-law melt rheology ODE
    # (identical to _solve_viscoelastic_melt_flow_si) with exact retraction backlash conservation
    # driven by Kalico's actual motor velocity, while keeping q_cmd = nominal geometric flow.
    q_act_override: np.ndarray | None = None
    if e_vel_signed is not None and n > 1:
        d_fil_m = cfg.filament_diameter_mm * 1e-3
        a_fil_m2 = 0.25 * math.pi * d_fil_m * d_fil_m
        c_m_per_n = cfg.effective_compliance_um_per_n * 1e-6
        inv_c = 1.0 / c_m_per_n
        n_rheo = float(cfg.melt_rheology_n)
        inv_n_rheo = 1.0 / n_rheo
        k_v_si = float(cfg.melt_rheology_k_n_per_mm_s_n) * (1000.0 ** n_rheo)
        tau_melt_s = max(float(cfg.melt_chamber_tau_s), 1e-5)

        v_mot_arr = e_vel_signed * 1e-3  # m/s (signed: includes PA pressure-relief & retractions!)
        q_noz = np.zeros(n, dtype=np.float64)
        dx_m = 0.0
        f_ch = 0.0
        retract_deficit_m = 0.0
        n_sub = 4
        for idx_t in range(n):
            dt_i = float(dt_step[idx_t]) if idx_t > 0 else dt_med
            v_mot_i = float(v_mot_arr[idx_t])
            if is_retract[idx_t]:
                # Stationary retraction relieves spring compression first, then opens backlash gap
                pull_m = max(0.0, -v_mot_i * dt_i)
                if dx_m > 0.0:
                    used = min(dx_m, pull_m)
                    dx_m -= used
                    pull_m -= used
                retract_deficit_m = min(0.008, retract_deficit_m + pull_m)
                f_ch = dx_m * inv_c if dx_m > 0.0 else 0.0
                q_noz[idx_t] = 0.0
                continue
            if is_unretract[idx_t]:
                # Stationary unretract refills backlash gap; excess feeds into chamber pre-pressurization
                push_m = max(0.0, v_mot_i * dt_i)
                paid = min(retract_deficit_m, push_m)
                retract_deficit_m -= paid
                q_noz[idx_t] = 0.0
                continue
            if is_travel[idx_t]:
                if abs(v_mot_i) > 1e-5 and retract_deficit_m <= 1e-9:
                    # Pre-move PA pressure-priming ramp (v_xy still < 1.5 mm/s): integrate into dx_m!
                    dx_m = max(-0.002, dx_m + v_mot_i * dt_i)
                    f_spring = dx_m * inv_c if dx_m > 0.0 else 0.0
                    beta_p = dt_i / (tau_melt_s + dt_i)
                    f_ch = (1.0 - beta_p) * f_ch + beta_p * f_spring
                else:
                    # Pure XY travel: chamber pressure bleeds naturally
                    decay = math.exp(-dt_i / max(tau_melt_s * 4.0, 0.015))
                    dx_m *= decay
                    f_ch *= decay
                q_noz[idx_t] = 0.0
                continue
            # Active extrusion: any tiny residual unretract tail pays down retract_deficit_m first
            if retract_deficit_m > 1e-9 and v_mot_i > 0.0:
                push_m = v_mot_i * dt_i
                paid = min(retract_deficit_m, push_m)
                retract_deficit_m -= paid
                v_mot_i = max(0.0, (push_m - paid) / max(dt_i, 1e-9))
            dt_sub = dt_i / float(n_sub)
            beta = dt_sub / (tau_melt_s + dt_sub)
            one_m_beta = 1.0 - beta
            v_noz = 0.0
            for _ in range(n_sub):
                f_spring_pred = dx_m * inv_c if dx_m > 0.0 else 0.0
                f_pred = one_m_beta * f_ch + beta * f_spring_pred
                if f_pred > 1e-9:
                    ratio = f_pred / k_v_si
                    v_pred = ratio ** inv_n_rheo
                    dv_df = (inv_n_rheo / k_v_si) * (ratio ** (inv_n_rheo - 1.0))
                    jac = dv_df * beta * inv_c
                else:
                    v_pred = 0.0
                    jac = 0.0
                dx_m += dt_sub * (v_mot_i - v_pred) / (1.0 + dt_sub * jac)
                if dx_m < -0.002:
                    dx_m = -0.002
                f_spring_new = dx_m * inv_c if dx_m > 0.0 else 0.0
                f_ch = one_m_beta * f_ch + beta * f_spring_new
                v_noz = (f_ch / k_v_si) ** inv_n_rheo if f_ch > 1e-9 else 0.0
            q_noz[idx_t] = a_fil_m2 * v_noz * 1e9
        q_act_override = q_noz
        q_cmd = np.where(~is_travel, v_xy_act_est * cfg.line_width_mm * cfg.layer_height_mm, 0.0)
    if nominal_segments:
        xc, yc, labels = _project_points_to_nominal_segments(xa, ya, za, is_travel, nominal_segments)
    else:
        labels = ["travel" if bool(is_travel[i]) else "outer_wall" for i in range(n)]

    traj = NozzleTrajectory3D(
        t_s=t_s,
        x_cmd_mm=xc,
        y_cmd_mm=yc,
        z_cmd_mm=zc,
        x_act_mm=xa,
        y_act_mm=ya,
        z_act_mm=za,
        q_cmd_mm3_s=q_cmd,
        q_act_mm3_s=q_act_override,
        cpap_duty=cpap,
        hotend_temp_c=t_blk,
        feature_labels=labels,
        layer_idx=layer_idx,
        is_travel=is_travel,
        is_retract=is_retract,
        nominal_od_mm=nominal_od_mm,
        nominal_id_hole_mm=nominal_id_hole_mm,
        printer_name=params.name,
        source=f"wire_to_plant:{wire_result.plant_mode}",
    )
    return build_virtual_print_3d_from_trajectory(
        traj,
        params,
        config=cfg,
        thresholds=thresholds,
    )


def generate_calibration_coupon_trajectory(
    *,
    layers: int = 3,
    layer_height_mm: float = 0.20,
    od_square_mm: float = 24.0,
    id_hole_diameter_mm: float = 10.0,
    bridge_span_mm: float = 16.0,
    feed_mm_s: float = 200.0,
    dt_s: float = 0.0005,
    ringing_amp_um: float = 18.0,
    ringing_freq_hz: float = 115.0,
    ringing_decay_mm: float = 6.0,
    corner_rounding_um: float = 35.0,
    center_xy_mm: tuple[float, float] = (150.0, 150.0),
    line_width_mm: float = 0.45,
) -> NozzleTrajectory3D:
    """Generate a deterministic multi-layer calibration coupon trajectory for virtual metrology.

    Each layer contains:
    - Closed outer square perimeter (tests OD, 90° corners, ringing decay, VFA, Z-seam),
    - Travel/retraction jump to an inner circular hole (tests retraction ooze & ID hole error),
    - Travel/retraction jump to an elevated bridge/overhang span (tests CPAP lag & droop).
    """
    cx, cy = float(center_xy_mm[0]), float(center_xy_mm[1])
    half_od = 0.5 * (od_square_mm - line_width_mm)  # Centerline square so outer edges equal od_square_mm
    r_hole = 0.5 * (id_hole_diameter_mm + line_width_mm)  # Centerline radius so inner opening equals id_hole_diameter_mm
    q_nom = feed_mm_s * line_width_mm * layer_height_mm

    t_list: list[np.ndarray] = []
    xc_list: list[np.ndarray] = []
    yc_list: list[np.ndarray] = []
    zc_list: list[np.ndarray] = []
    xa_list: list[np.ndarray] = []
    ya_list: list[np.ndarray] = []
    za_list: list[np.ndarray] = []
    qc_list: list[np.ndarray] = []
    li_list: list[np.ndarray] = []
    tr_list: list[np.ndarray] = []
    rt_list: list[np.ndarray] = []
    fl_list: list[str] = []

    t_cursor = 0.0

    def _trapezoid_profile(dist_mm: float, v_cruise: float, accel_mm_s2: float = 12000.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(t_local_s, s_mm, v_mm_s)`` for a smooth trapezoidal segment."""
        v_end = 8.0
        vc = min(max(v_cruise, v_end + 1.0), math.sqrt(v_end * v_end + accel_mm_s2 * max(dist_mm, 1e-6)))
        ta = max(0.0, (vc - v_end) / accel_mm_s2)
        d_acc = 0.5 * (v_end + vc) * ta
        d_cr = max(0.0, dist_mm - 2.0 * d_acc)
        tc = d_cr / max(vc, 1e-6)
        dur = max(2.0 * ta + tc, 4.0 * dt_s)
        n_pts = max(6, int(round(dur / dt_s)) + 1)
        tm = np.linspace(0.0, dur, n_pts)
        s = np.empty(n_pts, dtype=np.float64)
        v = np.empty(n_pts, dtype=np.float64)
        m_a = tm <= ta
        m_c = (tm > ta) & (tm <= ta + tc)
        m_d = tm > ta + tc
        s[m_a] = v_end * tm[m_a] + 0.5 * accel_mm_s2 * tm[m_a] ** 2
        v[m_a] = v_end + accel_mm_s2 * tm[m_a]
        s[m_c] = d_acc + vc * (tm[m_c] - ta)
        v[m_c] = vc
        td_el = tm[m_d] - ta - tc
        s[m_d] = d_acc + d_cr + vc * td_el - 0.5 * accel_mm_s2 * td_el ** 2
        v[m_d] = np.maximum(v_end, vc - accel_mm_s2 * td_el)
        s = np.clip(s, 0.0, dist_mm)
        s[-1] = dist_mm
        return tm, s, v

    def _append_segment(
        p0: tuple[float, float],
        p1: tuple[float, float],
        z_mm: float,
        layer_i: int,
        feat: str,
        is_travel: bool,
        speed: float,
        add_ringing: bool = False,
        is_retract: bool = False,
    ) -> None:
        nonlocal t_cursor
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        tm, s, v_prof = _trapezoid_profile(dist, speed)
        n_pts = len(tm)
        u = s / max(dist, 1e-9)
        ts = t_cursor + tm
        xc = p0[0] + u * (p1[0] - p0[0])
        yc = p0[1] + u * (p1[1] - p0[1])
        zc = np.full(n_pts, z_mm, dtype=np.float64)

        xa = xc.copy()
        ya = yc.copy()
        if add_ringing and dist > 1.0:
            ux_v = (p1[0] - p0[0]) / dist
            uy_v = (p1[1] - p0[1]) / dist
            nx_v = -uy_v
            ny_v = ux_v
            # Decaying post-corner ringing along wall normal
            decay = np.exp(-s / max(ringing_decay_mm, 0.5))
            wave_mm = (ringing_amp_um * 1e-3) * decay * np.sin(2.0 * math.pi * ringing_freq_hz * tm)
            # Slight inward corner rounding near start/end of side
            rnd_mm = (corner_rounding_um * 1e-3) * (
                np.exp(-s / 0.8) + np.exp(-(dist - s) / 0.8)
            )
            xa += nx_v * (wave_mm + rnd_mm)
            ya += ny_v * (wave_mm + rnd_mm)

        t_list.append(ts)
        xc_list.append(xc)
        yc_list.append(yc)
        zc_list.append(zc)
        xa_list.append(xa)
        ya_list.append(ya)
        za_list.append(zc.copy())
        qc_list.append(
            np.zeros(n_pts) if is_travel else (v_prof * line_width_mm * layer_height_mm)
        )
        li_list.append(np.full(n_pts, layer_i, dtype=np.int32))
        tr_list.append(np.full(n_pts, is_travel, dtype=bool))
        rt_list.append(np.full(n_pts, is_retract, dtype=bool))
        fl_list.extend([feat] * n_pts)
        t_cursor = float(ts[-1]) + dt_s

    sq = [
        (cx - half_od, cy - half_od),
        (cx + half_od, cy - half_od),
        (cx + half_od, cy + half_od),
        (cx - half_od, cy + half_od),
        (cx - half_od, cy - half_od),
    ]

    for l_idx in range(max(1, int(layers))):
        z_mm = (l_idx + 1) * layer_height_mm
        # 1. Outer square perimeter (4 sides)
        for k in range(4):
            _append_segment(sq[k], sq[k + 1], z_mm, l_idx, "outer_wall", False, feed_mm_s, add_ringing=(k > 0))

        # 2. Travel with retraction to inner circular hole
        hole_start = (cx + r_hole, cy)
        _append_segment(sq[-1], hole_start, z_mm, l_idx, "travel", True, 350.0, is_retract=True)

        # 3. Inner circular hole (smooth trapezoidal speed profile)
        circ_len = 2.0 * math.pi * r_hole
        tm_c, s_c, v_c = _trapezoid_profile(circ_len, 0.8 * feed_mm_s)
        n_pts = len(tm_c)
        theta = (s_c / max(circ_len, 1e-9)) * (2.0 * math.pi)
        ts = t_cursor + tm_c
        xc = cx + r_hole * np.cos(theta)
        yc = cy + r_hole * np.sin(theta)
        zc = np.full(n_pts, z_mm, dtype=np.float64)
        t_list.append(ts)
        xc_list.append(xc)
        yc_list.append(yc)
        zc_list.append(zc)
        xa_list.append(xc.copy())
        ya_list.append(yc.copy())
        za_list.append(zc.copy())
        qc_list.append(v_c * line_width_mm * layer_height_mm)
        li_list.append(np.full(n_pts, l_idx, dtype=np.int32))
        tr_list.append(np.zeros(n_pts, dtype=bool))
        rt_list.append(np.zeros(n_pts, dtype=bool))
        fl_list.extend(["hole"] * n_pts)
        t_cursor = float(ts[-1]) + dt_s

        # 4. Travel with retraction to bridge span on top layers
        br_p0 = (cx - 0.5 * bridge_span_mm, cy + half_od + 4.0)
        br_p1 = (cx + 0.5 * bridge_span_mm, cy + half_od + 4.0)
        _append_segment(hole_start, br_p0, z_mm, l_idx, "travel", True, 350.0, is_retract=True)
        _append_segment(br_p0, br_p1, z_mm, l_idx, "bridge", False, 0.75 * feed_mm_s)

        # 5. Travel back to start for next layer
        if l_idx < layers - 1:
            _append_segment(br_p1, sq[0], z_mm, l_idx, "travel", True, 350.0, is_retract=True)

    return NozzleTrajectory3D(
        t_s=np.concatenate(t_list),
        x_cmd_mm=np.concatenate(xc_list),
        y_cmd_mm=np.concatenate(yc_list),
        z_cmd_mm=np.concatenate(zc_list),
        x_act_mm=np.concatenate(xa_list),
        y_act_mm=np.concatenate(ya_list),
        z_act_mm=np.concatenate(za_list),
        q_cmd_mm3_s=np.concatenate(qc_list),
        feature_labels=fl_list,
        layer_idx=np.concatenate(li_list),
        is_travel=np.concatenate(tr_list),
        is_retract=np.concatenate(rt_list),
        nominal_od_mm=od_square_mm,
        nominal_id_hole_mm=id_hole_diameter_mm,
        printer_name="CalibrationCoupon",
        source="builtin_calibration_coupon",
    )


def generate_calibration_coupon_gcode(
    *,
    layers: int = 2,
    layer_height_mm: float = 0.20,
    od_square_mm: float = 24.0,
    id_hole_diameter_mm: float = 10.0,
    bridge_span_mm: float = 16.0,
    feed_mm_s: float = 200.0,
    center_xy_mm: tuple[float, float] = (150.0, 150.0),
    line_width_mm: float = 0.45,
    filament_diameter_mm: float = 1.75,
    hole_segments: int = 48,
    use_feature_tags: bool = True,
) -> tuple[str, list[tuple[float, float, float, float, float, str]], tuple[float, float, float]]:
    """Generate real G-code for the multi-layer 3D calibration coupon (OD square + ID hole + bridge).

    Returns ``(gcode_text, nominal_segments, origin_xyz_mm)`` where ``origin_xyz_mm`` is the
    exact ``SET_KINEMATIC_POSITION`` starting coordinate used by Kalico batch mode.
    """
    cx, cy = float(center_xy_mm[0]), float(center_xy_mm[1])
    # The CAD dimensions describe bead edges, while G-code follows its center.
    half_od = 0.5 * (od_square_mm - line_width_mm)
    r_hole = 0.5 * (id_hole_diameter_mm + line_width_mm)
    a_fil = 0.25 * math.pi * (float(filament_diameter_mm) ** 2)
    e_per_mm = (float(line_width_mm) * float(layer_height_mm)) / max(a_fil, 1e-6)
    f_print = float(feed_mm_s) * 60.0
    f_bridge = 0.75 * f_print
    f_travel = 21000.0
    f_retract = 2400.0

    sq = [
        (cx - half_od, cy - half_od),
        (cx + half_od, cy - half_od),
        (cx + half_od, cy + half_od),
        (cx - half_od, cy + half_od),
    ]
    origin_xyz = (sq[0][0], sq[0][1], float(layer_height_mm))
    lines = [
        "G90",
        "M83",
        f"SET_KINEMATIC_POSITION X={origin_xyz[0]:.3f} Y={origin_xyz[1]:.3f} Z={origin_xyz[2]:.3f}",
        "M106 S128",
    ]
    nominal_segments: list[tuple[float, float, float, float, float, str]] = []

    for l_idx in range(max(1, int(layers))):
        z_mm = (l_idx + 1) * float(layer_height_mm)
        if l_idx > 0:
            lines.append(f"G0 Z{z_mm:.3f} F1800")
            lines.append(f"G0 X{sq[0][0]:.3f} Y{sq[0][1]:.3f} F{f_travel:.0f}")
            lines.append(f"G1 E0.6000 F{f_retract:.0f}")

        # 1. Outer square perimeter
        if use_feature_tags:
            lines.append('SET_PRINT_FEATURE FEATURE="Outer wall"')
        px, py = sq[0]
        for nxt in (sq[1], sq[2], sq[3], sq[0]):
            dist = math.hypot(nxt[0] - px, nxt[1] - py)
            lines.append(f"G1 X{nxt[0]:.3f} Y{nxt[1]:.3f} E{dist * e_per_mm:.5f} F{f_print:.0f}")
            nominal_segments.append((px, py, nxt[0], nxt[1], z_mm, "outer_wall"))
            px, py = nxt

        # 2. Retract & travel to inner hole
        hx0, hy0 = cx + r_hole, cy
        lines.append(f"G1 E-0.6000 F{f_retract:.0f}")
        if use_feature_tags:
            lines.append('SET_PRINT_FEATURE FEATURE="Travel"')
        lines.append(f"G0 X{hx0:.3f} Y{hy0:.3f} F{f_travel:.0f}")
        lines.append(f"G1 E0.6000 F{f_retract:.0f}")

        # 3. Inner hole polygon
        if use_feature_tags:
            lines.append('SET_PRINT_FEATURE FEATURE="Outer wall"')
        px, py = hx0, hy0
        n_seg = max(16, int(hole_segments))
        for k in range(1, n_seg + 1):
            ang = 2.0 * math.pi * k / n_seg
            nx = cx + r_hole * math.cos(ang)
            ny = cy + r_hole * math.sin(ang)
            dist = math.hypot(nx - px, ny - py)
            lines.append(f"G1 X{nx:.3f} Y{ny:.3f} E{dist * e_per_mm:.5f} F{0.85 * f_print:.0f}")
            nominal_segments.append((px, py, nx, ny, z_mm, "hole"))
            px, py = nx, ny

        # 4. Retract & travel to bridge span with CPAP boost
        bx0, by0 = cx - 0.5 * float(bridge_span_mm), cy + half_od + 4.0
        bx1, by1 = cx + 0.5 * float(bridge_span_mm), cy + half_od + 4.0
        lines.append(f"G1 E-0.6000 F{f_retract:.0f}")
        if use_feature_tags:
            lines.append('SET_PRINT_FEATURE FEATURE="Bridge"')
        lines.append("M106 S255")
        lines.append(f"G0 X{bx0:.3f} Y{by0:.3f} F{f_travel:.0f}")
        lines.append(f"G1 E0.6000 F{f_retract:.0f}")
        bdist = math.hypot(bx1 - bx0, by1 - by0)
        lines.append(f"G1 X{bx1:.3f} Y{by1:.3f} E{bdist * e_per_mm:.5f} F{f_bridge:.0f}")
        nominal_segments.append((bx0, by0, bx1, by1, z_mm, "bridge"))
        lines.append("M106 S128")
        lines.append(f"G1 E-0.6000 F{f_retract:.0f}")

    lines.append("G4 P50")
    return "\n".join(lines) + "\n", nominal_segments, origin_xyz


def run_live_klippy_virtual_print_3d(
    spec: Any,
    kalico_repo: str | pathlib.Path | None = None,
    *,
    gcode_text: str | None = None,
    cfg_text: str | None = None,
    layers: int = 2,
    layer_height_mm: float = 0.20,
    line_width_mm: float = 0.45,
    feed_mm_s: float = 200.0,
    od_square_mm: float = 24.0,
    id_hole_diameter_mm: float = 10.0,
    bridge_span_mm: float = 16.0,
    shaper_type_x: str = "smooth_flatness",
    shaper_type_y: str | None = None,
    damping_ratio_x: float | None = None,
    damping_ratio_y: float | None = None,
    max_accel_mm_s2: float | None = None,
    scv_mm_s: float | None = None,
    corner_spline_tolerance_mm: float = 0.0,
    max_jerk_mm_s3: float = 0.0,
    enable_shape_aware_shaping: bool = False,
    time_scale_shapers: bool = False,
    enable_belt_map: bool = False,
    pa_model: str = "recipr",
    cpap_lookahead: bool = True,
    plant_mode: str = "auto",
    enable_foc_host_table_ff: bool = False,
    include_frame_mode: bool = True,
    config: VirtualPrint3DConfig | None = None,
    thresholds: MetrologyThresholds | None = None,
    timeout_s: float = 45.0,
) -> tuple[VirtualPrint3DResult, WireToPlantResult]:
    """Boot real Kalico ``klippy.py`` in batch mode, replay its binary step stream into
    PrintSim's 25 kHz multiphysics plant, and build a full 3D deposited-bead metrology result.
    """
    from .kalico_bridge import resolve_kalico_repo
    from .klippy_batch import batch_geometry_kwargs, generate_dual_ouroboros_batch_cfg
    from .plant import PlantParams
    from .wire_to_plant import WirePlantConfig, replay_klippy_batch_to_plant

    repo = resolve_kalico_repo(kalico_repo)
    params = PlantParams.from_printer_spec(spec)
    bx_mm, by_mm, bz_mm = (float(v) for v in spec.kinematics.build_volume_mm)
    center_xy = (0.5 * bx_mm, 0.5 * by_mm)

    nominal_segments: list[tuple[float, float, float, float, float, str]] | None = None
    origin_xyz = (center_xy[0] - 0.5 * od_square_mm, center_xy[1] - 0.5 * od_square_mm, layer_height_mm)
    nom_od: float | None = od_square_mm
    nom_id: float | None = id_hole_diameter_mm
    if gcode_text is None:
        gcode_text, nominal_segments, origin_xyz = generate_calibration_coupon_gcode(
            layers=layers,
            layer_height_mm=layer_height_mm,
            od_square_mm=od_square_mm,
            id_hole_diameter_mm=id_hole_diameter_mm,
            bridge_span_mm=bridge_span_mm,
            feed_mm_s=feed_mm_s,
            center_xy_mm=center_xy,
            line_width_mm=line_width_mm,
            use_feature_tags=(cfg_text is None),
            filament_diameter_mm=(config or spec.toolhead.extruder).filament_diameter_mm,
        )
    else:
        nom_od = None
        nom_id = None
        if "SET_KINEMATIC_POSITION" not in gcode_text.upper() and "G28" not in gcode_text.upper():
            gcode_text = f"SET_KINEMATIC_POSITION X=0 Y=0 Z={layer_height_mm:.3f}\n" + gcode_text
            origin_xyz = (0.0, 0.0, layer_height_mm)
        else:
            origin_xyz = (0.0, 0.0, 0.0)

    if config is not None:
        vp_cfg = dataclasses.replace(config)
    else:
        ext_spec = spec.toolhead.extruder
        bowden_len = ext_spec.filament_path_length_mm
        if ext_spec.type == "bowden":
            bowden_len += ext_spec.bowden_tube_length_mm
        vp_cfg = VirtualPrint3DConfig(
            line_width_mm=float(line_width_mm),
            layer_height_mm=float(layer_height_mm),
            bowden_length_mm=bowden_len,
            filament_diameter_mm=ext_spec.filament_diameter_mm,
            # Real klippy.py wire e_vel already carries Kalico's live kin_extruder.c PA;
            # avoid double-applying synthetic PA on top of real firmware PA.
            pa_mode="none",
            cpap_lookahead_ms=200.0 if cpap_lookahead else 0.0,
        )

    if cfg_text is None:
        a_lim = float(max_accel_mm_s2 or spec.kinematics.max_accel_mm_s2)
        v_lim = float(spec.kinematics.max_velocity_mm_s)
        scv = float(scv_mm_s or spec.kinematics.square_corner_velocity_mm_s)
        sh_y = shaper_type_y or shaper_type_x
        # The inverse-model smoothers cancel a fixed-shaft spring. The
        # workspace map supplies relative variation around that frequency.
        def local_frequency(px: float, py: float, axis: str) -> float:
            freq = params.sample_spatial_freq_hz(px, py, axis)
            shaper = shaper_type_x if axis == "x" else sh_y
            locked = getattr(params, f"locked_rotor_{axis}_hz", None)
            if (spec.kinematics.drive_type == "foc_servo" and locked
                    and shaper.startswith("smooth_flatness")):
                freq *= locked / getattr(params, f"f_{axis}_hz")
            return freq

        fx_center = local_frequency(*center_xy, "x")
        fy_center = local_frequency(*center_xy, "y")
        bm_pts_x = [0.15 * bx_mm, 0.5 * bx_mm, 0.85 * bx_mm]
        bm_pts_y = [0.15 * by_mm, 0.5 * by_mm, 0.85 * by_mm]
        bm_grid_x = [[local_frequency(px, py, "x") for px in bm_pts_x] for py in bm_pts_y]
        bm_grid_y = [[local_frequency(px, py, "y") for px in bm_pts_x] for py in bm_pts_y]
        # Calibrate Kalico PA model directly against the printer's physical filament compliance
        # & shear-thinning melt rheology (same physics model used by the 3D viscoelastic plant).
        a_fil_mm2 = 0.25 * math.pi * (vp_cfg.filament_diameter_mm ** 2)
        v_e_cruise_mm_s = max(4.0, float(feed_mm_s) * float(line_width_mm) * float(layer_height_mm) / a_fil_mm2)
        c_mm_per_n = vp_cfg.effective_compliance_um_per_n * 1e-3
        k_lin, a_nl, b_nl = _fit_pa_models(
            c_mm_per_n,
            float(vp_cfg.melt_rheology_k_n_per_mm_s_n),
            float(vp_cfg.melt_rheology_n),
            v_e_cruise_mm_s,
        )
        pa_key = pa_model if pa_model in ("linear", "tanh", "recipr", "power_law") else "linear"
        pa_v_lin = 3.0
        pa_lin_adv = 0.0
        pa_nl_off = 0.0
        pa_pl_exp: float | None = None
        if pa_model != "none":
            if pa_key == "linear":
                pa_lin_adv = float(k_lin)
            elif pa_key == "recipr":
                # kin_extruder.c: nonlinear_offset * (1 - 1/(1 + v/v_lin)) = (off/v_lin)*v / (1 + v/v_lin)
                pa_lin_adv = 0.0
                pa_v_lin = 1.0 / max(float(b_nl), 1e-4)
                pa_nl_off = float(a_nl) * pa_v_lin
            elif pa_key == "power_law":
                # Dynamic melt-chamber-compensated power-law PA: blends steady-state shear-thinning
                # compliance C*K_v*v^n with melt relaxation lag tau_melt*v so high-accel corners
                # begin depressurizing early enough to beat finite melt-chamber lag.
                n_rheo_p = float(vp_cfg.melt_rheology_n)
                n_pl = min(0.75, max(0.55, n_rheo_p + 0.15))
                pa_pl_exp = n_pl
                pa_v_lin = 3.0
                dx_ref_mm = (
                    c_mm_per_n * float(vp_cfg.melt_rheology_k_n_per_mm_s_n) * (pa_v_lin ** n_rheo_p)
                    + float(vp_cfg.melt_chamber_tau_s) * pa_v_lin
                )
                pa_lin_adv = dx_ref_mm / pa_v_lin
            else:
                pa_lin_adv = float(k_lin)
        cfg_text = generate_dual_ouroboros_batch_cfg(
            **batch_geometry_kwargs(spec),
            f_x_hz=fx_center,
            f_y_hz=fy_center,
            max_x_accel_mm_s2=a_lim,
            max_y_accel_mm_s2=a_lim,
            max_velocity_mm_s=v_lim,
            square_corner_velocity_mm_s=scv,
            bed_x_mm=bx_mm,
            bed_y_mm=by_mm,
            bed_z_mm=bz_mm,
            shaper_type_x=shaper_type_x,
            shaper_type_y=sh_y,
            damping_ratio_x=damping_ratio_x,
            damping_ratio_y=damping_ratio_y,
            pa_model=pa_key,
            linear_advance=pa_lin_adv,
            nonlinear_offset=pa_nl_off,
            linearization_velocity=pa_v_lin,
            pa_power_exponent=pa_pl_exp,
            pa_smooth_time_s=max(0.005, min(0.015, 0.50 * float(feed_mm_s) / max(a_lim, 1000.0))),
            enable_feature_accel=True,
            enable_cpap_lookahead=bool(cpap_lookahead),
            enable_belt_map=bool(enable_belt_map),
            time_scale_shapers=bool(time_scale_shapers),
            belt_map_x_points=bm_pts_x if enable_belt_map else None,
            belt_map_y_points=bm_pts_y if enable_belt_map else None,
            belt_map_freq_x_grid=bm_grid_x if enable_belt_map else None,
            belt_map_freq_y_grid=bm_grid_y if enable_belt_map else None,
            enable_shape_aware_shaping=bool(enable_shape_aware_shaping),
            corner_spline_tolerance_mm=float(corner_spline_tolerance_mm),
            max_jerk_mm_s3=float(max_jerk_mm_s3),
            scurve_enabled=(max_jerk_mm_s3 > 0.0),
            enable_gcode_arcs=True,
            feature_overrides={
                "outer_wall_max_x_accel": a_lim,
                "outer_wall_max_y_accel": a_lim,
                "bridge_max_x_accel": a_lim,
                "bridge_max_y_accel": a_lim,
                "travel_max_x_accel": min(a_lim * 1.5, 100_000.0),
                "travel_max_y_accel": min(a_lim * 1.5, 100_000.0),
            },
        )

    wcfg = WirePlantConfig(
        include_frame_mode=bool(include_frame_mode),
        use_spatial_fea_stiffness=True,
        bed_origin_xy_mm=(float(origin_xyz[0]), float(origin_xyz[1])),
    )
    resolved_plant_mode = str(plant_mode or "auto").strip().lower()
    if resolved_plant_mode == "stepper":
        resolved_plant_mode = "open_loop_stepper"
    if resolved_plant_mode == "auto":
        resolved_plant_mode = "foc" if spec.kinematics.drive_type == "foc_servo" else "open_loop_stepper"
    if resolved_plant_mode not in ("foc", "open_loop_stepper"):
        raise ValueError(f"Unsupported plant mode {plant_mode!r}")
    wire_res = replay_klippy_batch_to_plant(
        repo,
        cfg_text,
        gcode_text,
        params=params,
        config=wcfg,
        plant_mode=resolved_plant_mode,
        timeout_s=timeout_s,
    )
    if not wire_res.klippy_batch_passed:
        errs = wire_res.extra.get("klippy_error_lines", [])
        tail = wire_res.extra.get("klippy_log_tail", "")
        raise RuntimeError(f"Live klippy.py batch failed: {errs}\n{tail}")

    wire_res.extra["foc_host_table_ff"] = False
    wire_res.extra["feedforward_source"] = "not_requested" if not enable_foc_host_table_ff else "unavailable"
    if enable_foc_host_table_ff and resolved_plant_mode == "foc" and len(wire_res.t_s) >= 4:
        import importlib.util

        from .plant import _axis_steps, drive_motor_pair
        from .wire_to_plant import _build_spatial_fea_series, _motion_metrics

        ff_mod_path = repo / "klippy" / "extras" / "tmc4671_ff_table.py"
        if ff_mod_path.is_file():
            ff_spec = importlib.util.spec_from_file_location("_kalico_tmc4671_ff_table", ff_mod_path)
            if ff_spec is not None and ff_spec.loader is not None:
                ff_mod = importlib.util.module_from_spec(ff_spec)
                ff_spec.loader.exec_module(ff_mod)
                PlannedLoad = ff_mod.PlannedLoad
                t_s = wire_res.t_s
                dt_s = float(t_s[1] - t_s[0])
                dt_ff = 0.001
                step_k = max(1, int(round(dt_ff / max(dt_s, 1e-6))))
                t_1k = t_s[::step_k]
                x_1k = wire_res.x_cmd_mm[::step_k] * 1e-3
                y_1k = wire_res.y_cmd_mm[::step_k] * 1e-3
                vx_1k = np.gradient(x_1k, t_1k)
                vy_1k = np.gradient(y_1k, t_1k)
                ax_1k = np.gradient(vx_1k, t_1k)
                ay_1k = np.gradient(vy_1k, t_1k)
                r_p = params.pulley_radius_m
                kt = params.kt_peak_nm_per_a
                m_rot = params.rotor_inertia_kg_m2 / (r_p * r_p)
                corexy = spec.architecture == "corexy"
                share = 1.0 / ((2 if corexy else 1) * params.motors_per_belt)
                pl_x = PlannedLoad(params.locked_rotor_x_hz or params.f_x_hz, params.zeta_x)
                pl_y = PlannedLoad(params.locked_rotor_y_hz or params.f_y_hz, params.zeta_y)
                iq_x_1k = np.zeros_like(t_1k)
                iq_y_1k = np.zeros_like(t_1k)
                for k_idx in range(len(t_1k)):
                    dt_k = float(t_1k[k_idx] - t_1k[k_idx - 1]) if k_idx > 0 else dt_ff
                    pl_x.advance(float(ax_1k[k_idx]), dt_k)
                    pl_y.advance(float(ay_1k[k_idx]), dt_k)
                    # Synthetic uniform load sharing across the configured drives.
                    f_drag_x = share * params.rail_friction_n * math.tanh(
                        float(vx_1k[k_idx]) / max(params.rail_friction_v0_m_s, 1e-4)
                    )
                    f_drag_y = share * params.rail_friction_n * math.tanh(
                        float(vy_1k[k_idx]) / max(params.rail_friction_v0_m_s, 1e-4)
                    )
                    fx_m = m_rot * float(ax_1k[k_idx]) + share * params.m_x_kg * pl_x.accel() + f_drag_x
                    fy_m = m_rot * float(ay_1k[k_idx]) + share * params.m_y_kg * pl_y.accel() + f_drag_y
                    iq_x_1k[k_idx] = fx_m * r_p / kt
                    iq_y_1k[k_idx] = fy_m * r_p / kt
                vx_25k = np.interp(t_s, t_1k, vx_1k) * 1e3
                vy_25k = np.interp(t_s, t_1k, vy_1k) * 1e3
                iq_x_25k = np.interp(t_s, t_1k, iq_x_1k)
                iq_y_25k = np.interp(t_s, t_1k, iq_y_1k)
                fsx, fsy = _build_spatial_fea_series(
                    params, wire_res.x_cmd_mm, wire_res.y_cmd_mm, (origin_xyz[0], origin_xyz[1])
                )
                x_steps = _axis_steps(
                    params, t_s, t_s, wire_res.x_cmd_mm, vx_25k, iq_x_25k,
                    wire_res.x_cmd_mm, vx_25k, iq_x_25k,
                    axis="x", corexy=corexy, include_frame_mode=bool(include_frame_mode), freq_scale_series=fsx,
                )
                y_steps = _axis_steps(
                    params, t_s, t_s, wire_res.y_cmd_mm, vy_25k, iq_y_25k,
                    wire_res.y_cmd_mm, vy_25k, iq_y_25k,
                    axis="y", corexy=corexy, seed=43, include_frame_mode=bool(include_frame_mode), freq_scale_series=fsy,
                )
                sx, sy, electrical = drive_motor_pair(params, x_steps, y_steps, corexy=corexy)
                extra = dict(wire_res.extra, **electrical, foc_host_table_ff=True,
                             velocity_reference="modeled_planned_load",
                             offset_source="modeled_planned_load_no_host_queue",
                             feedforward_source="modeled_planned_load_no_host_queue",
                             peak_frame_mode_um=max(sx.peak_frame_mode_um, sy.peak_frame_mode_um))
                motion = _motion_metrics(
                    t_s, wire_res.x_cmd_mm, wire_res.y_cmd_mm, sx.x_load_mm, sy.y_load_mm,
                    wire_res.e_vel_mm_s, wcfg, extra,
                )
                wire_res = dataclasses.replace(
                    wire_res,
                    **motion,
                    extra=extra,
                    passed=(electrical["electrically_feasible"] and wire_res.step_timing.passed
                            and wire_res.corexy_sync.sync_ok
                            and wire_res.tmc_ff.monotonic and wire_res.missed_steps == 0
                            and math.isfinite(motion["max_contour_err_um"])
                            and math.isfinite(motion["peak_tracking_lag_um"])),
                    x_act_mm=sx.x_load_mm,
                    y_act_mm=sy.y_load_mm,
                    peak_iq_a=electrical["peak_motor_iq_a"],
                    peak_vq_v=electrical["peak_requested_vq_v"],
                )

    vp_res = build_virtual_print_3d_from_wire(
        wire_res,
        params,
        layer_height_mm=layer_height_mm,
        config=vp_cfg,
        thresholds=thresholds,
        xy_offset_mm=(origin_xyz[0], origin_xyz[1]),
        z_offset_mm=origin_xyz[2],
        nominal_segments=nominal_segments,
        nominal_od_mm=nom_od,
        nominal_id_hole_mm=nom_id,
    )
    vp_res.source = f"live_klippy:{shaper_type_x}:{resolved_plant_mode}"
    if enable_foc_host_table_ff:
        vp_res.source += f":ff={wire_res.extra['feedforward_source']}"
    return vp_res, wire_res


__all__ = [
    "DEFECT_CHANNEL_NAMES",
    "BeadMesh3D",
    "MetrologyGate",
    "MetrologyThresholds",
    "NozzleTrajectory3D",
    "VirtualMetrologyScorecard",
    "VirtualPrint3DConfig",
    "VirtualPrint3DResult",
    "build_virtual_print_3d_from_sim2d",
    "build_virtual_print_3d_from_trajectory",
    "build_virtual_print_3d_from_wire",
    "export_bead_mesh_ply",
    "export_bead_mesh_stl",
    "generate_calibration_coupon_gcode",
    "generate_calibration_coupon_trajectory",
    "run_live_klippy_virtual_print_3d",
]

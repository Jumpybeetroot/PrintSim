"""Tests for 3D Multi-Axis/Multi-Z SIL Plant, Multi-Firmware Adapters & Slicer-in-the-Loop."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib

import numpy as np
import pytest

from printsim.schema import PrinterSpec
from printsim.sil.firmware_adapter import (
    AdapterRunConfig,
    FirmwareAdapter,
    KalicoAdapter,
    MainlineKlipperAdapter,
    MarlinAdapter,
    RepRapFirmwareAdapter,
    ServalAdapter,
    SlicerConfig,
    generate_canonical_benchmark_gcode,
    ingest_motion_trace,
    parse_gcode_3d_moves,
    postprocess_gcode_for_kalico,
    run_firmware_ab_benchmark,
    run_slicer_pipeline,
)
from printsim.sil.kalico_bridge import resolve_kalico_repo
from printsim.sil.plant_3d import (
    BedMeshSurface3D,
    IdexConfig3D,
    MultiToolConfig,
    MultiToolFaultEvent,
    MultiToolStateMachine,
    Plant3DParams,
    ToolSpec3D,
    Trajectory3D,
    ZDriveConfig3D,
    run_quad_gantry_level,
    run_z_tilt_adjust,
    simulate_3d_plant,
)

EXAMPLES_DIR = pathlib.Path(__file__).resolve().parents[1] / "examples"


def _load_example(filename: str) -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / filename)


def _make_simple_3d_square(
    *,
    cx_mm: float = 150.0,
    cy_mm: float = 150.0,
    side_mm: float = 30.0,
    z_start_mm: float = 0.2,
    z_end_mm: float = 0.2,
    n_samples: int = 800,
    duration_s: float = 0.8,
    e_total_mm: float = 12.0,
    tool_index: np.ndarray | None = None,
    idex_mode: str = "primary",
) -> Trajectory3D:
    """Build a smooth closed 3D square trajectory for deterministic plant tests."""
    t_s = np.linspace(0.0, duration_s, n_samples, dtype=float)
    s = np.linspace(0.0, 4.0, n_samples, dtype=float)
    half = 0.5 * side_mm
    x = np.empty(n_samples, dtype=float)
    y = np.empty(n_samples, dtype=float)
    for i, u in enumerate(s):
        if u < 1.0:
            x[i] = cx_mm - half + side_mm * u
            y[i] = cy_mm - half
        elif u < 2.0:
            x[i] = cx_mm + half
            y[i] = cy_mm - half + side_mm * (u - 1.0)
        elif u < 3.0:
            x[i] = cx_mm + half - side_mm * (u - 2.0)
            y[i] = cy_mm + half
        else:
            x[i] = cx_mm - half
            y[i] = cy_mm + half - side_mm * min(u - 3.0, 1.0)
    z = np.linspace(z_start_mm, z_end_mm, n_samples, dtype=float)
    e = np.linspace(0.0, e_total_mm, n_samples, dtype=float)
    return Trajectory3D(
        name="simple_3d_square",
        t_s=t_s,
        x_mm=x,
        y_mm=y,
        z_mm=z,
        e_mm=e,
        tool_index=tool_index,
        idex_mode=idex_mode,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# 1. Multi-Z Leveling (4-Z Voron 2.4 QGL, 3-Z Trident Z-Tilt), Bed Mesh,
#    Z-Wobble/Backlash & Z-Height Modal Frequency Evolution
# ---------------------------------------------------------------------------


def test_voron24_qgl_and_trident_ztilt_convergence() -> None:
    v24_spec = _load_example("ldo_voron_24_revd_300.yaml")
    v24_z = ZDriveConfig3D.from_printer_spec(v24_spec)
    assert v24_z.z_architecture == "belted_quad_z"
    assert v24_z.is_flying_gantry is True

    qgl_res = run_quad_gantry_level(
        v24_z,
        initial_corner_skew_mm=(0.55, -0.35, 0.40, -0.25),
        retry_tolerance_um=10.0,
        max_retries=8,
        seed=11,
    )
    assert qgl_res.converged is True
    assert qgl_res.initial_spread_um > 250.0
    assert qgl_res.final_spread_um <= 10.0
    assert qgl_res.iterations >= 2
    assert abs(qgl_res.residual_roll_mrad) < 0.1
    assert abs(qgl_res.residual_pitch_mrad) < 0.1

    trident_spec = _load_example("voron_trident_300.yaml")
    tri_z = ZDriveConfig3D.from_printer_spec(trident_spec)
    assert tri_z.z_architecture == "leadscrew_triple"
    assert tri_z.is_flying_gantry is False

    ztilt_res = run_z_tilt_adjust(
        tri_z,
        initial_leadscrew_tilt_mm=(0.70, -0.45, -0.25),
        retry_tolerance_um=10.0,
        max_retries=8,
        seed=22,
    )
    assert ztilt_res.converged is True
    assert ztilt_res.initial_spread_um > 400.0
    assert ztilt_res.final_spread_um <= 10.0
    assert ztilt_res.iterations >= 2
    assert abs(ztilt_res.residual_roll_mrad) < 0.1
    assert abs(ztilt_res.residual_pitch_mrad) < 0.1


def test_bed_mesh_compensation_and_fadeout_tracking() -> None:
    spec = _load_example("voron_trident_300.yaml")
    plant = Plant3DParams.from_printer_spec(spec, include_bed_fea=True)
    # Inject a pronounced 80 um parabolic bowl warp so compensation benefit is unambiguous
    xs = np.linspace(0.0, 300.0, 7)
    ys = np.linspace(0.0, 300.0, 7)
    xx, yy = np.meshgrid(xs - 150.0, ys - 150.0)
    warp_um = 80.0 * ((xx / 150.0) ** 2 + (yy / 150.0) ** 2) - 40.0
    mesh_on = BedMeshSurface3D(
        x_coords_mm=xs,
        y_coords_mm=ys,
        true_surface_um=warp_um,
        measured_mesh_um=warp_um.copy(),
        compensation_enabled=True,
        fade_start_mm=1.0,
        fade_end_mm=10.0,
    )
    mesh_off = BedMeshSurface3D(
        x_coords_mm=xs,
        y_coords_mm=ys,
        true_surface_um=warp_um,
        measured_mesh_um=warp_um.copy(),
        compensation_enabled=False,
    )
    traj_fl = _make_simple_3d_square(cx_mm=150.0, cy_mm=150.0, side_mm=180.0, z_start_mm=0.2, z_end_mm=0.2)

    plant.bed_mesh = mesh_off
    res_off = simulate_3d_plant(plant, traj_fl)
    plant.bed_mesh = mesh_on
    res_on = simulate_3d_plant(plant, traj_fl)

    assert res_on.first_layer_z_err_rms_um < 0.35 * res_off.first_layer_z_err_rms_um
    # Verify Klipper fade-out goes to zero above fade_end_mm
    z_high = np.array([15.0, 20.0])
    comp_high = mesh_on.sample_mesh_compensation_um(np.array([10.0, 290.0]), np.array([10.0, 290.0]), z_high)
    assert np.allclose(comp_high, 0.0, atol=1e-9)


def test_z_wobble_backlash_and_z_height_modal_evolution() -> None:
    v24 = _load_example("ldo_voron_24_revd_300.yaml")
    tri = _load_example("voron_trident_300.yaml")
    p_v24 = Plant3DParams.from_printer_spec(v24, include_bed_fea=False)
    p_tri = Plant3DParams.from_printer_spec(tri, include_bed_fea=False)

    # Multi-layer climb from Z=0.2 to Z=220 mm across many lead pitches
    traj_tall = _make_simple_3d_square(
        side_mm=24.0, z_start_mm=0.2, z_end_mm=220.0, n_samples=1000, duration_s=2.0
    )
    res_v24 = simulate_3d_plant(p_v24, traj_tall)
    res_tri = simulate_3d_plant(p_tri, traj_tall)

    # Both soften slightly with Z, and flying-gantry Voron 2.4 softens more than fixed-gantry Trident
    assert res_v24.f_y_end_hz < res_v24.f_y_start_hz
    v24_drop_pct = 100.0 * (res_v24.f_y_start_hz - res_v24.f_y_end_hz) / res_v24.f_y_start_hz
    tri_drop_pct = 100.0 * (res_tri.f_y_start_hz - res_tri.f_y_end_hz) / res_tri.f_y_start_hz
    assert v24_drop_pct > tri_drop_pct

    # Leadscrew wobble & Z reversal backlash test
    p_wobble = Plant3DParams.from_printer_spec(tri, include_bed_fea=False)
    p_wobble.z_drive.z_wobble_xy_amp_um = 12.0
    p_wobble.z_drive.z_backlash_um = 30.0
    # Z-hop up and back down to trigger axial backlash reversal
    t_s = np.linspace(0.0, 0.6, 600)
    z_hop = 2.0 + 1.5 * np.sin(2.0 * math.pi * t_s / 0.6)
    traj_hop = Trajectory3D(
        name="zhop_backlash",
        t_s=t_s,
        x_mm=np.full_like(t_s, 150.0),
        y_mm=np.full_like(t_s, 150.0),
        z_mm=z_hop,
        e_mm=np.zeros_like(t_s),
    )
    res_wob = simulate_3d_plant(p_wobble, traj_hop)
    assert res_wob.max_z_wobble_xy_um >= 10.0
    assert res_wob.max_z_err_um >= 10.0


# ---------------------------------------------------------------------------
# 2. All Architectures: CoreXY, Bedslinger (+ Part Mass), Delta, CoreXZ, IDEX
# ---------------------------------------------------------------------------


def test_bedslinger_live_part_mass_accumulation_and_freq_drop() -> None:
    spec = _load_example("cartesian_bedslinger.yaml")
    plant = Plant3DParams.from_printer_spec(spec, include_bed_fea=False)
    assert plant.architecture == "cartesian_bedslinger"

    # Simulate depositing ~250 g of filament (~84,000 mm of 1.75 mm filament)
    # Include a retraction dip in the middle to verify retraction-debt tracking (no phantom mass)
    n = 600
    t_s = np.linspace(0.0, 1.2, n)
    e_mm = np.linspace(0.0, 84_000.0, n)
    # Insert a -5 mm retract and +5 mm deretract that must net zero extra mass
    e_mm[300:310] -= 5.0
    traj = Trajectory3D(
        name="bedslinger_heavy_part",
        t_s=t_s,
        x_mm=110.0 + 15.0 * np.sin(2.0 * math.pi * t_s),
        y_mm=110.0 + 15.0 * np.cos(2.0 * math.pi * t_s),
        z_mm=np.linspace(0.2, 40.0, n),
        e_mm=e_mm,
    )
    res = simulate_3d_plant(plant, traj)
    expected_mass_g = 84_000.0 * math.pi * (0.5 * 1.75) ** 2 * 1e-3 * plant.filament_density_g_cm3
    assert math.isclose(res.part_mass_final_g, expected_mass_g, rel_tol=0.02)
    assert res.part_mass_final_g > 200.0
    # Increasing bed + part mass must reduce Y modal frequency significantly
    assert res.f_y_end_hz < res.f_y_start_hz * 0.96


def test_delta_jacobian_workspace_and_tower_limits() -> None:
    spec = _load_example("delta_racer.yaml")
    plant = Plant3DParams.from_printer_spec(spec, include_bed_fea=False)
    assert plant.architecture == "delta"
    bx, by, _ = plant.build_volume_mm

    # Valid circular trajectory well inside Delta build radius
    n = 500
    t_s = np.linspace(0.0, 1.0, n)
    ang = 2.0 * math.pi * t_s
    traj_ok = Trajectory3D(
        name="delta_circle_ok",
        t_s=t_s,
        x_mm=0.5 * bx + 45.0 * np.cos(ang),
        y_mm=0.5 * by + 45.0 * np.sin(ang),
        z_mm=np.linspace(10.0, 30.0, n),
        e_mm=np.linspace(0.0, 15.0, n),
    )
    res_ok = simulate_3d_plant(plant, traj_ok)
    assert res_ok.delta_workspace_ok is True
    assert res_ok.delta_max_tower_vel_mm_s > 50.0
    assert res_ok.delta_tower_limit_exceeded is False

    # Out-of-reach trajectory outside arm reach must be flagged
    traj_oob = Trajectory3D(
        name="delta_oob",
        t_s=np.linspace(0.0, 0.2, 100),
        x_mm=np.linspace(0.5 * bx, 0.5 * bx + plant.delta.delta_arm_length_mm + 200.0, 100),
        y_mm=np.full(100, 0.5 * by),
        z_mm=np.full(100, 10.0),
        e_mm=np.zeros(100),
    )
    res_oob = simulate_3d_plant(plant, traj_oob)
    assert res_oob.delta_workspace_ok is False


def test_corexz_gravity_torque_bias_and_part_mass() -> None:
    spec = _load_example("cartesian_bedslinger.yaml")
    plant = Plant3DParams.from_printer_spec(
        spec, include_bed_fea=False, architecture_override="corexz"
    )
    assert plant.architecture == "corexz"
    assert plant.z_drive.z_architecture == "corexz_belted"

    traj = _make_simple_3d_square(
        cx_mm=110.0, cy_mm=110.0, side_mm=20.0, z_start_mm=0.2, z_end_mm=12.0, e_total_mm=400.0
    )
    res = simulate_3d_plant(plant, traj)
    assert res.corexz_gravity_torque_nm > 0.01
    assert res.part_mass_final_g > 0.5
    assert res.rms_xy_err_um < 500.0


def test_idex_copy_mirror_and_collision_detection() -> None:
    spec = _load_example("box_cartesian_renocart.yaml")
    idex_cfg = IdexConfig3D(
        mode="copy",
        t0_park_x_mm=-35.0,
        t1_park_x_mm=335.0,
        min_carriage_separation_mm=40.0,
        copy_offset_x_mm=150.0,
        mirror_plane_x_mm=150.0,
    )
    plant = Plant3DParams.from_printer_spec(
        spec,
        include_bed_fea=False,
        architecture_override="idex",
        idex_config=idex_cfg,
    )
    assert plant.architecture == "idex"

    # Safe copy mode: T0 around X=60..90 mm, T1 around X=210..240 mm (150 mm separation)
    traj_copy = _make_simple_3d_square(cx_mm=75.0, cy_mm=120.0, side_mm=30.0, idex_mode="copy")
    res_copy = simulate_3d_plant(plant, traj_copy)
    assert res_copy.idex_mode == "copy"
    assert res_copy.x2_load_mm is not None
    assert res_copy.idex_collision_detected is False
    assert res_copy.idex_min_clearance_mm is not None and res_copy.idex_min_clearance_mm > 140.0

    # Safe mirror mode: T0 stays <= 115 mm so T1 stays >= 185 mm (clearance >= 70 mm)
    traj_mirror_ok = _make_simple_3d_square(cx_mm=90.0, cy_mm=120.0, side_mm=30.0, idex_mode="mirror")
    res_m_ok = simulate_3d_plant(plant, traj_mirror_ok)
    assert res_m_ok.idex_collision_detected is False
    assert res_m_ok.idex_min_clearance_mm is not None and res_m_ok.idex_min_clearance_mm > 60.0

    # Unsafe mirror mode: T0 approaches mirror plane X=150 -> clearance < 40 mm -> collision detected
    traj_mirror_hit = _make_simple_3d_square(cx_mm=142.0, cy_mm=120.0, side_mm=20.0, idex_mode="mirror")
    res_m_hit = simulate_3d_plant(plant, traj_mirror_hit)
    assert res_m_hit.idex_collision_detected is True


# ---------------------------------------------------------------------------
# 3. Toolchanger / MMU / INDX State Machine & Fault Recovery
# ---------------------------------------------------------------------------


def test_toolchanger_mmu_indx_state_machines_and_faults() -> None:
    # 1. Toolchanger vs INDX vs MMU swap characteristics
    sm_tc = MultiToolStateMachine(MultiToolConfig.preset("toolchanger", num_tools=4), seed=1)
    sm_indx = MultiToolStateMachine(MultiToolConfig.preset("indx", num_tools=4), seed=1)
    sm_mmu = MultiToolStateMachine(MultiToolConfig.preset("mmu", num_tools=4), seed=1)

    for sm in (sm_tc, sm_indx, sm_mmu):
        sm.start_print()
        sm.execute_tool_change(1, at_time_s=30.0)
        sm.execute_tool_change(2, at_time_s=65.0)

    rep_tc = sm_tc.build_report()
    rep_indx = sm_indx.build_report()
    rep_mmu = sm_mmu.build_report()

    assert rep_tc.swap_count == 2
    assert "DOCKING" in rep_tc.state_trace and "PICKING" in rep_tc.state_trace
    assert "UNLOADING" in rep_mmu.state_trace and "LOADING" in rep_mmu.state_trace
    assert rep_indx.total_swap_time_s < rep_tc.total_swap_time_s < rep_mmu.total_swap_time_s
    assert rep_indx.total_purge_mass_g < rep_mmu.total_purge_mass_g
    assert rep_tc.total_ooze_volume_mm3 > 0.0

    # 2. Recoverable runout & tangle + unrecoverable tangle abort
    cfg_faults = MultiToolConfig.preset("mmu", num_tools=2)
    cfg_faults.fault_events = (
        MultiToolFaultEvent(fault_type="runout", trigger_time_s=0.2, tool_index=0, recoverable=True, recovery_delay_s=15.0),
        MultiToolFaultEvent(fault_type="tangle", trigger_time_s=0.5, tool_index=1, recoverable=True, recovery_delay_s=8.0),
    )
    spec = _load_example("voron_trident_300.yaml")
    plant = Plant3DParams.from_printer_spec(
        spec,
        include_bed_fea=False,
        architecture_override="toolchanger",
        multi_tool_config=cfg_faults,
    )
    # Trajectory switching from T0 to T1 mid-run
    n = 400
    tools = np.where(np.arange(n) < 200, 0, 1)
    traj = _make_simple_3d_square(n_samples=n, duration_s=0.8, tool_index=tools)
    res = simulate_3d_plant(plant, traj)
    assert res.multi_tool_report is not None
    assert res.multi_tool_report.swap_count == 1
    assert res.multi_tool_report.runout_events == 1
    assert res.multi_tool_report.tangle_events == 1
    assert math.isclose(res.multi_tool_report.fault_recovery_time_s, 23.0, abs_tol=1e-6)
    assert res.multi_tool_report.aborted is False

    # Unrecoverable tangle -> ABORTED state
    cfg_abort = MultiToolConfig.preset("mmu", num_tools=2)
    cfg_abort.fault_events = (
        MultiToolFaultEvent(fault_type="tangle", trigger_time_s=0.1, tool_index=0, recoverable=False),
    )
    sm_ab = MultiToolStateMachine(cfg_abort)
    sm_ab.start_print()
    assert sm_ab.check_and_handle_faults(0.15) is True
    assert sm_ab.build_report().final_state == "ABORTED"

    # Dynamic toolhead mass shift on toolchanger changes f_x_trace_hz
    cfg_mass = MultiToolConfig(
        system_type="toolchanger",
        tools=(
            ToolSpec3D(tool_index=0, name="T0_light", mass_g=180.0),
            ToolSpec3D(tool_index=1, name="T1_heavy", mass_g=420.0),
        ),
    )
    plant_tc = Plant3DParams.from_printer_spec(
        spec,
        include_bed_fea=False,
        architecture_override="toolchanger",
        multi_tool_config=cfg_mass,
    )
    res_tc = simulate_3d_plant(plant_tc, traj)
    assert res_tc.f_x_end_hz < res_tc.f_x_start_hz * 0.75


# ---------------------------------------------------------------------------
# 4. Slicer-in-the-Loop Pipeline, Kalico Post-Processing & Arc Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "benchmark_name",
    ["benchy_bow", "m3_m5_holes", "arachne_thin_wall", "multi_island_seam", "full_suite"],
)
@pytest.mark.parametrize("with_kalico", [False, True], ids=["standalone", "kalico"])
def test_canonical_benchmarks_and_kalico_postprocess_pipeline(
    benchmark_name: str, with_kalico: bool, tmp_path: pathlib.Path,
) -> None:
    repo = resolve_kalico_repo() if with_kalico else tmp_path
    if with_kalico and not (repo / "scripts" / "kalico_gcode_postprocess.py").is_file():
        pytest.skip("Kalico G-code postprocessor is not installed")
    slicer_res = run_slicer_pipeline(
        SlicerConfig(
            benchmark_name=benchmark_name,  # type: ignore[arg-type]
            num_layers=2,
            prefer_external_slicer=False,
            kalico_repo=repo,
            enable_kalico_postprocess=True,
            enable_arc_fitting=True,
            enable_cpap_lookahead=True,
        )
    )
    assert slicer_res.slicer_source == "canonical_builtin"
    assert len(slicer_res.raw_gcode.splitlines()) > 20
    assert slicer_res.postprocess_summary.applied is with_kalico
    if with_kalico:
        assert slicer_res.postprocess_summary.source == "kalico_script"
        assert slicer_res.postprocess_summary.feature_transitions >= 2
    else:
        assert slicer_res.postprocess_summary.source == "unavailable"
        assert slicer_res.postprocessed_gcode == slicer_res.raw_gcode

    raw_moves = parse_gcode_3d_moves(slicer_res.raw_gcode)
    pp_moves = parse_gcode_3d_moves(slicer_res.postprocessed_gcode)
    assert len(raw_moves) >= 10
    assert len(pp_moves) >= 10

    # Total extruded filament E must be conserved across G2/G3 arc fitting + expansion
    e_raw = sum(m.de_mm for m in raw_moves)
    e_pp = sum(m.de_mm for m in pp_moves)
    assert math.isclose(e_raw, e_pp, rel_tol=1e-4, abs_tol=1e-4)

    if with_kalico and benchmark_name in ("m3_m5_holes", "full_suite"):
        assert slicer_res.postprocess_summary.arcs_fitted >= 2
        assert slicer_res.postprocess_summary.arc_e_drift_mm < 1e-6


# ---------------------------------------------------------------------------
# 5. Multi-Firmware Adapters, Trace Ingestion & Unified A/B Benchmarking
# ---------------------------------------------------------------------------


def test_firmware_adapter_protocol_and_trace_ingestion() -> None:
    adapters: list[FirmwareAdapter] = [
        KalicoAdapter(),
        MainlineKlipperAdapter(),
        ServalAdapter(),
        MarlinAdapter(),
        RepRapFirmwareAdapter(),
    ]
    for ad in adapters:
        assert isinstance(ad, FirmwareAdapter)

    # 1. Marlin CSV trace ingestion
    csv_trace = (
        "t_ms,x_mm,y_mm,z_mm,e_mm\n"
        "0,140.0,140.0,0.2,0.0\n"
        "10,145.0,140.0,0.2,0.2\n"
        "20,150.0,140.0,0.2,0.4\n"
        "30,150.0,145.0,0.2,0.6\n"
        "40,150.0,150.0,0.2,0.8\n"
    )
    spec = _load_example("voron_trident_300.yaml")
    marlin_ad = MarlinAdapter()
    marlin_res = marlin_ad.plan_gcode(
        "", spec, config=AdapterRunConfig(trace_source=csv_trace)
    )
    assert marlin_res.execution_mode == "trace_ingested"
    assert math.isclose(marlin_res.duration_s, 0.04, abs_tol=1e-6)
    assert len(marlin_res.trajectory_3d.x_mm) == 5

    # 2. Marlin M114 colon-delimited telemetry log ingestion
    m114_log = (
        "T:0.000 X:10.00 Y:10.00 Z:0.20 E:0.00\n"
        "T:0.025 X:20.00 Y:10.00 Z:0.20 E:0.40\n"
        "T:0.050 X:20.00 Y:20.00 Z:0.20 E:0.80\n"
    )
    m114_res = ingest_motion_trace(m114_log, firmware_family="marlin")
    assert m114_res.execution_mode == "trace_ingested"
    assert math.isclose(m114_res.trajectory_3d.y_mm[-1], 20.0, abs_tol=1e-6)

    # 3. RepRapFirmware JSON trace ingestion
    rrf_json = json.dumps(
        {
            "samples": [
                {"time_s": 0.00, "pos_x": 100.0, "pos_y": 100.0, "pos_z": 0.2, "pos_e": 0.0},
                {"time_s": 0.02, "pos_x": 110.0, "pos_y": 100.0, "pos_z": 0.2, "pos_e": 0.3},
                {"time_s": 0.04, "pos_x": 110.0, "pos_y": 110.0, "pos_z": 0.2, "pos_e": 0.6},
            ]
        }
    )
    rrf_ad = RepRapFirmwareAdapter()
    rrf_res = rrf_ad.plan_gcode("", spec, config=AdapterRunConfig(trace_source=rrf_json))
    assert rrf_res.execution_mode == "trace_ingested"
    assert rrf_res.firmware_family == "reprapfirmware"
    assert math.isclose(rrf_res.duration_s, 0.04, abs_tol=1e-6)


def test_unified_multi_firmware_ab_benchmark_end_to_end() -> None:
    spec = _load_example("voron_trident_300.yaml")
    adapters: list[FirmwareAdapter] = [
        MainlineKlipperAdapter(name="klipper_mzv"),
        KalicoAdapter(name="kalico_flatness"),
        ServalAdapter(name="serval_clothoid_kv"),
        MarlinAdapter(name="marlin_jd_zv"),
        RepRapFirmwareAdapter(name="rrf_daa"),
    ]
    report = run_firmware_ab_benchmark(
        spec,
        adapters,
        slicer_config=SlicerConfig(
            benchmark_name="benchy_bow",
            num_layers=2,
            prefer_external_slicer=False,
            enable_kalico_postprocess=True,
        ),
        adapter_config=AdapterRunConfig(dt_sample_s=4e-4),
        baseline_name="klipper_mzv",
        include_bed_fea=False,
    )

    assert len(report.entries) == 5
    assert len(report.pairwise_deltas) == 4
    assert report.baseline_name == "klipper_mzv"

    for entry in report.entries:
        assert entry.duration_s > 0.05
        assert math.isfinite(entry.rms_xy_err_um)
        assert math.isfinite(entry.worst_geom_err_um)
        assert math.isfinite(entry.rms_z_err_um)

    # Verify serialization and Markdown scorecard output
    as_dict = report.to_dict()
    assert len(as_dict["entries"]) == 5
    md = report.to_markdown()
    assert "klipper_mzv" in md
    assert "kalico_flatness" in md
    assert "serval_clothoid_kv" in md
    assert "marlin_jd_zv" in md
    assert "rrf_daa" in md


def test_serval_adapter_single_layer_clothoid_c2_path() -> None:
    spec = _load_example("voron_trident_300.yaml")
    corner_gcode = (
        "G90\nM83\n"
        "G0 X130 Y130 Z0.2 F18000\n"
        "G1 X170 Y130 E1.2 F12000\n"
        "G1 X170 Y170 E1.2 F12000\n"
    )
    serval = ServalAdapter(name="serval_c2", shaper_type="zv", mode_inverse="kelvin_voigt")
    plan = serval.plan_gcode(corner_gcode, spec, config=AdapterRunConfig(dt_sample_s=2e-4))
    assert plan.metadata.get("clothoid_c2") is True
    assert plan.duration_s > 0.05
    plant = Plant3DParams.from_printer_spec(spec, include_bed_fea=False)
    sim = simulate_3d_plant(plant, plan.trajectory_3d)
    assert sim.rms_xy_err_um < 250.0
    assert not sim.missed_step_detected


def test_kelvin_voigt_linear_ramp_has_zero_zoh_phase_lead() -> None:
    """Sub-step linear interpolation must eliminate +0.5 * v * dt ZOH phase-lead bias."""
    from printsim.sil.plant_3d import _integrate_kelvin_voigt_axis

    v_m_s = 0.25  # 250 mm/s
    dt_s = 5e-4  # 500 us (ZOH bug would inject +62.5 um lead)
    omega_n = 2.0 * math.pi * 120.0
    x_l, v_l = 0.0, v_m_s
    max_err_um = 0.0
    for step in range(1, 200):
        p_prev = v_m_s * (step - 1) * dt_s
        p_curr = v_m_s * step * dt_s
        x_l, v_l, _ = _integrate_kelvin_voigt_axis(
            p_curr,
            v_m_s,
            x_l,
            v_l,
            m_kg=0.4,
            omega_n_rad_s=omega_n,
            zeta=0.05,
            f_fric_n=0.0,
            f_ext_n=0.0,
            dt_s=dt_s,
            pos_cmd_prev_m=p_prev,
            vel_cmd_prev_m_s=v_m_s,
        )
        max_err_um = max(max_err_um, abs(x_l - p_curr) * 1e6)
    assert max_err_um < 1e-6


def test_pareto_verdict_guards_geometric_regression() -> None:
    """A candidate with much worse corner geometry must not be marked pareto_dominant."""
    from printsim.sil.firmware_adapter import FirmwareBenchmarkEntry, _classify_ab_verdict

    spec = _load_example("voron_monolith_awd.yaml")
    rep = run_firmware_ab_benchmark(
        spec,
        [MainlineKlipperAdapter(name="base")],
        slicer_config=SlicerConfig(
            benchmark_name="benchy_bow",
            num_layers=1,
            prefer_external_slicer=False,
            enable_kalico_postprocess=False,
        ),
        adapter_config=AdapterRunConfig(dt_sample_s=4e-4),
    )
    base: FirmwareBenchmarkEntry = rep.entries[0]
    regressed_geom = dataclasses.replace(
        base,
        adapter_name="cand_bad_geom",
        duration_s=base.duration_s - 0.010,  # 10 ms faster
        rms_xy_err_um=base.rms_xy_err_um - 0.1,
        worst_geom_err_um=base.worst_geom_err_um + 25.0,  # +25 um worse corners
    )
    assert _classify_ab_verdict(base, regressed_geom) == "faster_less_accurate"


def test_kalico_adapter_live_binary_beats_klipper_on_m3_m5_holes() -> None:
    """When use_live_binary=True and a local Kalico checkout is available, KalicoAdapter
    replays the real klippy.py binary step stream (with State+Shape, C^2 corner-spline,
    adaptive arc_tolerance + shaper_pre_expand, and power_law PA) and beats mainline
    Klipper on both RMS XY error and worst geometric error on m3_m5_holes."""
    kal = KalicoAdapter(name="kalico_live")
    if not kal.is_live_available():
        pytest.skip("Local Kalico checkout not available for live-binary adapter test")
    spec = _load_example("voron_monolith_awd.yaml")
    rep = run_firmware_ab_benchmark(
        spec,
        [MainlineKlipperAdapter(name="klipper_mzv"), kal],
        slicer_config=SlicerConfig(
            benchmark_name="m3_m5_holes",
            num_layers=2,
            prefer_external_slicer=False,
            enable_kalico_postprocess=True,
        ),
        adapter_config=AdapterRunConfig(
            use_live_binary=True, dt_sample_s=4e-4,
            max_jerk_mm_s3=40_000_000, corner_spline_tolerance_mm=0.015,
        ),
        baseline_name="klipper_mzv",
        include_bed_fea=False,
    )
    by_name = {e.adapter_name: e for e in rep.entries}
    e_klip = by_name["klipper_mzv"]
    e_kal = by_name["kalico_live"]
    assert e_kal.execution_mode == "live_batch"
    assert e_kal.plan_result.wire_stats.get("passed") is True
    assert e_kal.plan_result.wire_stats.get("step_timing_ok") is True
    assert not e_kal.missed_step_detected
    assert e_kal.rms_xy_err_um < e_klip.rms_xy_err_um
    assert e_kal.worst_geom_err_um < e_klip.worst_geom_err_um

"""Tests for nozzle-driven gantry positioning and pose-aware collision detection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from printsim.fea.modal import solve_modal_fea
from printsim.geometry._builder_toolhead import resolve_nozzle_offset_m
from printsim.geometry.builder import build_assembly
from printsim.kinematics.collision import check_frame_clearance
from printsim.schema.printer import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_corexy_nozzle_tracks_bed_and_shifts_gantry_back() -> None:
    """Commanding nozzle rel pos (u, v, w) puts nozzle_tip on the bed point and shifts X-beam back by -noz_y."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    bx, by, _ = [v * 1e-3 for v in spec.kinematics.build_volume_mm]
    noz_off = resolve_nozzle_offset_m(spec)
    assert noz_off[1] < -0.04, "StealthBurner nozzle sticks forward (-Y) of the X-beam"

    for u, v in ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0), (0.2, 0.8)):
        asm = build_assembly(spec, toolhead_rel_pos=(u, v, 0.5), position_ref="nozzle")
        nm = asm.node_map
        ox, oy = float(asm.build_origin_m[0]), float(asm.build_origin_m[1])
        expected_noz_x = ox + u * bx
        expected_noz_y = oy + v * by

        actual_noz = nm["nozzle_tip"].position_m
        actual_th = nm["toolhead"].position_m
        assert actual_noz[0] == pytest.approx(expected_noz_x, abs=1e-5)
        assert actual_noz[1] == pytest.approx(expected_noz_y, abs=1e-5)
        assert actual_th[1] == pytest.approx(expected_noz_y - noz_off[1], abs=1e-5)
        assert actual_th[1] > expected_noz_y + 0.04


def test_forward_nozzle_offset_increases_rear_gantry_travel_and_triggers_collision() -> None:
    """A toolhead sticking further forward forces the X-beam further back and reduces rear clearance 1:1."""
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    short_noz = base.model_copy(deep=True)
    short_noz.toolhead.nozzle_offset_mm = (0.0, -25.0, -51.0)
    long_noz = base.model_copy(deep=True)
    long_noz.toolhead.nozzle_offset_mm = (0.0, -65.0, -51.0)

    asm_short = build_assembly(short_noz, toolhead_rel_pos=(0.5, 1.0, 0.5), position_ref="nozzle")
    asm_long = build_assembly(long_noz, toolhead_rel_pos=(0.5, 1.0, 0.5), position_ref="nozzle")

    y_short = float(asm_short.node_map["toolhead"].position_m[1]) * 1e3
    y_long = float(asm_long.node_map["toolhead"].position_m[1]) * 1e3
    assert (y_long - y_short) == pytest.approx(40.0, abs=0.2)

    pc_short = check_frame_clearance(asm_short).pose_clearance
    pc_long = check_frame_clearance(asm_long).pose_clearance
    assert pc_short is not None and pc_long is not None
    assert (
        pc_short["clearances_mm"]["xy_rear_mount_mm"]
        - pc_long["clearances_mm"]["xy_rear_mount_mm"]
    ) == pytest.approx(40.0, abs=0.2)
    assert pc_short["has_pose_collision"] is False
    assert pc_long["has_pose_collision"] is True
    assert any("Rear" in iss for iss in pc_long["issues"])


def test_corexy_z_zero_lands_nozzle_on_bed_surface() -> None:
    """At Z = 0 (w_rel = 0.0), nozzle tip lands right on the top surface of the heated bed."""
    for fname in ("voron_trident_300.yaml", "ldo_voron_24_revd_300.yaml", "vzbot_330_awd.yaml"):
        spec = PrinterSpec.from_yaml(EXAMPLES_DIR / fname)
        asm = build_assembly(spec, toolhead_rel_pos=(0.5, 0.5, 0.0), position_ref="nozzle")
        pc = check_frame_clearance(asm).pose_clearance
        assert pc is not None
        assert pc["clearances_mm"]["nozzle_to_bed_mm"] == pytest.approx(0.0, abs=0.2)


def test_bedslinger_and_delta_nozzle_positioning() -> None:
    """Bedslinger shifts moving Y bed for nozzle Y offset; Delta solves per-tower IK on XY moves."""
    bs = PrinterSpec.from_yaml(EXAMPLES_DIR / "cartesian_bedslinger.yaml")
    bs_short = bs.model_copy(deep=True)
    bs_short.toolhead.nozzle_offset_mm = (0.0, -20.0, -60.0)
    bs_long = bs.model_copy(deep=True)
    bs_long.toolhead.nozzle_offset_mm = (0.0, -55.0, -60.0)
    asm_bs_s = build_assembly(bs_short, toolhead_rel_pos=(0.5, 0.5, 0.5), position_ref="nozzle")
    asm_bs_l = build_assembly(bs_long, toolhead_rel_pos=(0.5, 0.5, 0.5), position_ref="nozzle")
    # Forward-sticking nozzle shifts bed center forward (-Y) by the same 35 mm delta
    dy_bed = (
        float(asm_bs_l.node_map["bed_surface"].position_m[1])
        - float(asm_bs_s.node_map["bed_surface"].position_m[1])
    ) * 1e3
    assert dy_bed == pytest.approx(-35.0, abs=0.2)

    delta = PrinterSpec.from_yaml(EXAMPLES_DIR / "delta_racer.yaml")
    asm_d_mid = build_assembly(delta, toolhead_rel_pos=(0.5, 0.5, 0.5), position_ref="nozzle")
    asm_d_edge = build_assembly(delta, toolhead_rel_pos=(0.5, 0.9, 0.5), position_ref="nozzle")
    car_z_mid = [float(asm_d_mid.node_map[f"c_{i}"].position_m[2]) for i in range(3)]
    car_z_edge = [float(asm_d_edge.node_map[f"c_{i}"].position_m[2]) for i in range(3)]
    assert np.std(car_z_mid) < 1e-6
    assert np.std(car_z_edge) > 0.01, "Moving Delta effector off-center must tilt per-tower carriage heights"
    pc_corner = check_frame_clearance(
        build_assembly(delta, toolhead_rel_pos=(1.0, 1.0, 0.5), position_ref="nozzle")
    ).pose_clearance
    assert pc_corner is not None and pc_corner["has_pose_collision"] is True


def test_geometry_dict_exposes_nozzle_and_gantry_pose_fields() -> None:
    """Serialized geometry payload includes nozzle_bed_pos_mm, gantry_xy_mm, and nozzle_offset_actual_mm."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")
    asm = build_assembly(spec, toolhead_rel_pos=(0.25, 0.75, 0.4), position_ref="nozzle")
    geo = asm.to_geometry_dict()
    assert geo["position_ref"] == "nozzle"
    assert geo["toolhead_rel_pos"] == [0.25, 0.75, 0.4]
    assert geo["nozzle_bed_pos_mm"] == [75.0, 225.0, 100.0]
    assert geo["gantry_xy_mm"][1] > geo["nozzle_world_mm"][1] + 40.0
    assert geo["nozzle_offset_actual_mm"][1] < -40.0


def test_shaper_frequency_varies_with_nozzle_location() -> None:
    """Testing shaper at bed corner vs bed center updates resonant frequencies cleanly."""
    spec = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    m_center = solve_modal_fea(
        build_assembly(spec, toolhead_rel_pos=(0.5, 0.5, 0.5), position_ref="nozzle"),
        include_adxl_diagnostic=False,
    )
    m_corner = solve_modal_fea(
        build_assembly(spec, toolhead_rel_pos=(0.0, 1.0, 0.5), position_ref="nozzle"),
        include_adxl_diagnostic=False,
    )
    assert m_corner.shaper_x.effective_freq_hz > m_center.shaper_x.effective_freq_hz

"""Closed-form motion and flow checks for the fixed-file upgrade comparison."""

import math

import pytest

from printsim.gcode.parser import generate_benchmark_gcode, parse_gcode_with_coverage
from printsim.gcode.upgrade_comparison import compare_upgrade_print

AREA = math.pi * (1.75 / 2) ** 2


def build(id="stock", *, flow=20.7, speed=400.0, accel=1000.0, **settings):
    return dict(id=id, max_flow_mm3_s=flow, max_speed_mm_s=speed, max_accel_mm_s2=accel,
                **settings)


def test_stock_covers_18_mm3_s_requested_and_faster_hotend_saves_no_time():
    # 100 mm at 100 mm/s, depositing 18 mm³. Only the start and stop add time.
    gcode = f"G1 X100 E{18 / AREA:.10f} F6000"
    result = compare_upgrade_print(gcode, [build(), build("higher_flow", flow=38)])
    assert result["peak_requested_flow_mm3_s"] == pytest.approx(18)
    for row in result["results"]:
        assert row["time_s"] == pytest.approx(100 / 100 + 100 / 1000)
        assert not any(row[k] for k in ("flow_limited", "accel_limited", "speed_limited"))
    assert result["results"][0]["time_s"] == result["results"][1]["time_s"]


def test_flow_and_motor_speed_caps_bind_only_when_reached():
    gcode = f"G1 X100 E{100 / AREA:.10f} F6000"
    result = compare_upgrade_print(gcode, [
        build(flow=20), build("hotter", flow=40), build("speed", speed=10),
    ])
    stock, hotter, speed = result["results"]
    assert result["peak_requested_flow_mm3_s"] == pytest.approx(100)
    assert stock["flow_limited"] and not stock["speed_limited"]
    assert stock["time_s"] == pytest.approx(100 / 20 + 20 / 1000)
    assert hotter["time_s"] == pytest.approx(100 / 40 + 40 / 1000)
    assert speed["speed_limited"] and not speed["flow_limited"]
    assert speed["time_s"] == pytest.approx(100 / 10 + 10 / 1000)


def test_machine_acceleration_or_lower_file_acceleration_controls_short_reversals():
    gcode = f"G91\nM83\nG1 X1 E{1 / AREA:.10f} F6000\nG1 X-1 E{1 / AREA:.10f}"
    builds = [build(accel=100), build("gantry", accel=400)]
    a, b = compare_upgrade_print(gcode, builds)["results"]
    # Both reverse at zero junction speed; two triangular 1-mm moves from/to rest.
    assert a["time_s"] == pytest.approx(4 * math.sqrt(1 / 100))
    assert a["accel_limited"] and not a["flow_limited"]
    assert b["time_s"] == pytest.approx(4 * math.sqrt(1 / 400))
    for row in compare_upgrade_print("M204 S25\n" + gcode, builds)["results"]:
        assert row["time_s"] == pytest.approx(4 * math.sqrt(1 / 25))
        assert row["file_accel_limited"] and not row["accel_limited"]


def test_file_speed_and_flow_factors_z_limits_dwells_and_extruder_moves():
    # One 10-mm hop at 5 mm/s (Z accel 25). Retraction/dwell interrupt lookahead.
    text = "M83\nG1 Z10 F600\nG1 E-2 F120\nG4 P1500\nM220 S50\nM221 S50\nG1 X100 E10 F6000"
    stock = build(max_z_speed_mm_s=5, max_z_accel_mm_s2=25, flow=100,
                  filament_diameter_mm=2.85)
    result = compare_upgrade_print(text, [stock])
    row = result["results"][0]
    assert row["time_s"] == pytest.approx(10 / 5 + 5 / 25 + 1 + 1.5 + 100 / 50 + 50 / 1000)
    assert row["speed_limited"]
    assert result["peak_requested_flow_mm3_s"] == pytest.approx(math.pi * (2.85 / 2)**2 * 2.5)


def test_fixed_benchmark_and_uploaded_identical_builds_use_the_same_settings():
    builds = [build(), build("equivalent", filament_diameter_mm=2.85)]
    result = compare_upgrade_print(None, builds)
    assert result["source"] == "benchmark" and result["move_count"] > 1000
    assert result["peak_requested_flow_mm3_s"] == pytest.approx(0.42 * 0.25 * 340, rel=5e-4)
    uploaded = compare_upgrade_print(generate_benchmark_gcode(build_center_xy=(25.0, 25.0)), builds)
    assert result["results"] == uploaded["results"]
    assert result["results"][0]["time_s"] == result["results"][1]["time_s"]
    assert "G28" in result["unmodeled_commands"]
    travel = compare_upgrade_print("G28\nM109 S200\nSTART_PRINT\nG0 X10 F600", builds)
    assert travel["source"] == "file"
    assert travel["peak_requested_flow_mm3_s"] == 0
    assert set(travel["unmodeled_commands"]) == {"G28", "M109", "START_PRINT"}


@pytest.mark.parametrize("gcode", ["", ";just comments", "G4 S1", "G20\nG1 X10",
                                   "M200 D1.75\nG1 X10 E2", "G2 I1000000000 J0",
                                   "T1\nG1 X10 E2", "ACTIVATE_EXTRUDER EXTRUDER=extruder1\nG1 X10"])
def test_invalid_empty_or_unbounded_toolpath_is_rejected(gcode):
    with pytest.raises(ValueError):
        compare_upgrade_print(gcode, [build()])


def test_expanded_move_limit_counts_lines_arcs_and_dwells():
    assert len(parse_gcode_with_coverage("G1 X1\nG4 S2", max_moves=2)[0]) == 2
    for gcode in ["G4 S2\nG1 X1", "G1 X1\nG4 S2", "G2 X10 Y10 I5 J5"]:
        with pytest.raises(ValueError, match="expanded moves"):
            parse_gcode_with_coverage(gcode, max_moves=1)


def test_klipper_velocity_override_and_explicit_linear_extrusion_mode():
    gcode = "G17\nM200 D0\nM200 S0\nT0\nM83\nSET_VELOCITY_LIMIT VELOCITY=10 ACCEL=100\nG1 X100 E10 F6000"
    result = compare_upgrade_print(gcode, [build()])
    assert result["results"][0]["time_s"] == pytest.approx(100 / 10 + 10 / 100)
    assert result["peak_requested_flow_mm3_s"] == pytest.approx(AREA)
    assert not {"G17", "M200", "SET_VELOCITY_LIMIT"} & set(result["unmodeled_commands"])


def test_filament_diameter_outside_computational_range_has_a_readable_error():
    with pytest.raises(ValueError, match="filament diameter"):
        compare_upgrade_print("G1 X10 E1", [build(filament_diameter_mm=1e300)])

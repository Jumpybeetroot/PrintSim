"""The inspection preview changes planner inputs without changing machine capabilities."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from printsim.api.server import create_app
from printsim.engine import evaluate_printer
from printsim.engine.print_preview import PrintPreviewRequest
from printsim.gcode.print_modes import PrintLimits, PrintProfile
from printsim.schema import PrinterSpec
from printsim.wasm_dispatch import dispatch_api_request

TRIDENT = Path("examples/ldo_voron_trident_revd_300.yaml")
ENDPOINT = "/api/print/preview"
STRESS = {"mode": "stress", "accel_mm_s2": 20_000, "speed_mm_s": 600, "flow_mm3_s": 45}


@pytest.fixture
def spec():
    return PrinterSpec.from_yaml(TRIDENT)


def _print(spec, gcode=None, **options):
    return evaluate_printer(
        spec, gcode_text=gcode, print_profile=PrintProfile(**options),
        include_advanced_analysis=False, part_fields=False,
    ).virtual_print


@pytest.mark.parametrize(
    "achievable, expected",
    [(41_800, 41_800), (14_000, 14_000), (5_400, 5_400), (0, 14_000), (math.inf, 14_000)],
)
def test_recommended_preview_tracks_the_model_in_both_directions(spec, achievable, expected):
    kin = spec.kinematics.model_copy(update={"max_accel_mm_s2": 14_000, "max_velocity_mm_s": 450})
    inputs = {
        "benchmark": True, "achievable_accel_mm_s2": achievable,
        "motor_velocity_mm_s": 1243, "capacity_mm3_s": 71.1,
    }
    recommended = PrintLimits.resolve(PrintProfile(mode="recommended"), kin, **inputs)
    assert recommended.accel_mm_s2 == expected
    assert recommended.speed_mm_s == 450
    assert recommended.flow_mm3_s == pytest.approx(0.98 * 71.1)
    assert PrintLimits.resolve(PrintProfile(mode="configured"), kin, **inputs).accel_mm_s2 == 14_000
    # A higher inspection limit must not change the conservative dashboard reference.
    assert PrintLimits.resolve(None, kin, **inputs).accel_mm_s2 == min(14_000, expected)


def test_higher_recommendation_reaches_the_planner_without_changing_the_build(spec):
    spec.kinematics.max_accel_mm_s2 = 2_000
    original = spec.model_dump()
    dashboard = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    expected = dashboard.motion_limits["achievable_max_accel_mm_s2"]
    assert expected > 2_000
    assert dashboard.virtual_print.peak_accel_mm_s2 == 2_000
    cube = _print(spec, mode="recommended")
    assert cube.limits.accel_mm_s2 == cube.peak_accel_mm_s2 == expected
    assert cube.total_time_s < dashboard.virtual_print.total_time_s
    free = _print(spec, "G1 X100 E1 F6000", mode="recommended")
    slower = _print(spec, "M204 S900\nG1 X100 E1 F6000", mode="recommended")
    assert free.peak_accel_mm_s2 == slower.limits.accel_mm_s2 == expected
    assert slower.peak_accel_mm_s2 == 900
    z = _print(spec, "G1 Z10 E1 F600", mode="recommended")
    assert z.peak_accel_mm_s2 <= spec.kinematics.max_z_accel_mm_s2
    assert _print(spec, mode="configured").peak_accel_mm_s2 == 2_000
    assert spec.model_dump() == original


def test_cube_defaults_to_machine_limits_and_can_fail_despite_good_shaping(spec):
    original = spec.model_dump()
    configured = PrintPreviewRequest(spec=spec).preview()["virtual_print"]
    recommended = PrintPreviewRequest(spec=spec, mode="recommended").preview()["virtual_print"]
    assert configured["limits"]["mode"] == "configured"
    assert configured["limits"]["source"] == "benchmark"
    assert configured["limits"]["flow_mm3_s"] is None
    assert configured["limits"]["peak_accel_mm_s2"] == spec.kinematics.max_accel_mm_s2
    assert configured["peak_print_speed_mm_s"] == spec.kinematics.max_velocity_mm_s
    assert configured["peak_volumetric_flow_mm3_s"] == pytest.approx(
        spec.kinematics.max_velocity_mm_s * 0.42 * 0.25, abs=0.01
    )
    assert configured["limits"]["peak_accel_mm_s2"] > recommended["limits"]["peak_accel_mm_s2"]
    assert configured["max_corner_smoothing_um"] > 120 > recommended["max_corner_smoothing_um"]
    assert configured["underextrusion_segments"] > 0 == recommended["underextrusion_segments"]
    assert recommended["corner_exceedances"]["100"] > 0 == recommended["smoothing_segments"]
    assert spec.model_dump() == original


def test_configured_custom_commands_and_recommended_per_move_flow_cap(spec):
    gcode = "M83\nM204 S900\nG1 X100 F1800 E1\nG1 Y100 F24000 E10"
    original = evaluate_printer(spec, gcode_text=gcode, include_advanced_analysis=False, part_fields=False)
    configured = original.virtual_print
    assert configured.limits.mode == "configured"
    assert configured.limits.source == "gcode"
    assert configured.peak_accel_mm_s2 == 900
    assert configured.segments[0].peak_speed_mm_s == 30
    assert configured.segments[1].source_line == 4
    assert configured.underextrusion_segments > 0
    recommended = _print(spec, gcode, mode="recommended")
    assert recommended.peak_accel_mm_s2 == 900
    assert recommended.segments[0].peak_speed_mm_s == 30
    assert recommended.peak_volumetric_flow_mm3_s == pytest.approx(
        original.thermal.max_volumetric_flow_mm3_s * 0.98
    )
    assert recommended.filament_used_mm == configured.filament_used_mm
    assert recommended.underextrusion_segments == 0


def test_stress_changes_only_extrusions_and_checks_real_machine(spec):
    gcode = "M83\nM204 S1000\nG0 X100 F1200\nG1 Y100 F2400 E2\nG4 P100\nG1 E-1 F300"
    before = spec.model_dump()
    base = _print(spec, gcode)
    stress = _print(spec, gcode, **STRESS)
    assert stress.peak_accel_mm_s2 == 20_000 > spec.kinematics.max_accel_mm_s2
    assert stress.peak_print_speed_mm_s == 600 > spec.kinematics.max_velocity_mm_s
    assert stress.peak_volumetric_flow_mm3_s == pytest.approx(45)
    assert stress.extruded_volume_mm3 == pytest.approx(100 * 45 / 600)
    assert stress.underextrusion_segments == 1
    assert stress.belt_slip_segments > 0
    assert stress.segments[0].peak_speed_mm_s == base.segments[0].peak_speed_mm_s == 20
    assert [(s.source_line, s.start_mm, s.end_mm) for s in stress.segments] == [
        (s.source_line, s.start_mm, s.end_mm) for s in base.segments
    ]
    assert spec.model_dump() == before
    assert _print(spec, gcode).to_dict() == base.to_dict()


def test_triangular_move_flow_is_proportional_to_achieved_speed(spec):
    report = _print(spec, "G1 X1 E1 F600", **STRESS)
    peak = math.sqrt(STRESS["accel_mm_s2"] * 1.0)
    assert report.peak_print_speed_mm_s == pytest.approx(peak)
    assert report.peak_volumetric_flow_mm3_s == pytest.approx(45.0 * peak / 600)
    segment = report.to_dict()["segments"][0]
    assert segment["peak_volumetric_flow_mm3_s"] == pytest.approx(report.peak_volumetric_flow_mm3_s)
    assert segment["peak_volumetric_flow_mm3_s"] > segment["volumetric_flow_mm3_s"]


def test_stress_preserves_z_limits_and_finite_jerk_peak(spec):
    z = _print(spec, "G1 Z10 E1 F600", **STRESS)
    assert z.peak_accel_mm_s2 <= spec.kinematics.max_z_accel_mm_s2
    assert z.peak_print_speed_mm_s <= spec.kinematics.max_z_velocity_mm_s
    spec.kinematics.max_jerk_mm_s3 = 100_000
    short = _print(spec, "G1 X1 E1 F600", **STRESS)
    assert 0 < short.peak_accel_mm_s2 < STRESS["accel_mm_s2"]


def test_inspection_uses_all_extrusions_and_strict_unrounded_thresholds(spec):
    report = _print(spec, "G1 X1 E1 F600")
    first = report.segments[0]
    report.segments = [
        replace(first, index=i, corner_smoothing_um=offset)
        for i, offset in enumerate((20, 50, 100, 100.0001, 200, 250))
    ] + [replace(first, index=6, is_extrusion=False, corner_smoothing_um=350)]
    for budget in (0, 2, 1500):
        data = report.to_dict(max_segments=budget)
        assert data["corner_exceedances"] == {"20": 5, "50": 4, "100": 3, "200": 1}
        assert len(data["segments"]) <= budget
    assert data["segments"][3]["corner_smoothing_um"] == 100.0001


def test_native_and_browser_preview_parity_and_validation(spec, monkeypatch):
    captures = []
    monkeypatch.setattr("printsim.api.server.record_simulation", lambda *args: captures.append(args))
    body = {"spec": spec.model_dump(mode="json"), "gcode_text": "M83\nG1 X100 E2 F2400", **STRESS}
    with TestClient(create_app()) as client:
        response = client.post(ENDPOINT, json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert set(result) == {"virtual_print"}
        assert result["virtual_print"]["limits"]["mode"] == "stress"
        wasm = dispatch_api_request("POST", ENDPOINT, json.dumps(body))
        assert wasm["status"] == 200
        assert json.loads(wasm["body_text"]) == result
        for invalid in (
            {"mode": "configured"}, {"mode": "other"}, {"speed_mm_s": 0},
            {"accel_mm_s2": None}, {"flow_mm3_s": 1001}, {"speed_mm_s": True},
        ):
            payload = {**body, **invalid}
            assert client.post(ENDPOINT, json=payload).status_code == 422
            assert dispatch_api_request("POST", ENDPOINT, json.dumps(payload))["status"] == 422
    assert not captures


def test_higher_recommended_preview_has_native_and_browser_parity(spec):
    spec.kinematics.max_accel_mm_s2 = 2_000
    body = {"spec": spec.model_dump(mode="json"), "mode": "recommended"}
    with TestClient(create_app()) as client:
        response = client.post(ENDPOINT, json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    limits = result["virtual_print"]["limits"]
    assert limits["peak_accel_mm_s2"] == limits["accel_mm_s2"] > 2_000
    wasm = dispatch_api_request("POST", ENDPOINT, json.dumps(body))
    assert wasm["status"] == 200
    assert json.loads(wasm["body_text"]) == result

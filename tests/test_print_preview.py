"""The inspection preview changes planner inputs without changing machine capabilities."""
from dataclasses import replace
import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from printsim.api.server import create_app
from printsim.engine import evaluate_printer
from printsim.engine.print_preview import PrintPreviewRequest
from printsim.gcode.print_modes import PrintProfile
from printsim.schema import PrinterSpec
from printsim.wasm_dispatch import dispatch_api_request


TRIDENT = Path("examples/ldo_voron_trident_revd_300.yaml")
ENDPOINT = "/api/print/preview"
STRESS = dict(mode="stress", accel_mm_s2=20_000, speed_mm_s=600, flow_mm3_s=45)


@pytest.fixture
def spec():
    return PrinterSpec.from_yaml(TRIDENT)


def _print(spec, gcode=None, **options):
    return evaluate_printer(
        spec, gcode_text=gcode, print_profile=PrintProfile(**options),
        include_advanced_analysis=False, part_fields=False,
    ).virtual_print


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
    body = dict(spec=spec.model_dump(mode="json"), gcode_text="M83\nG1 X100 E2 F2400", **STRESS)
    with TestClient(create_app()) as client:
        response = client.post(ENDPOINT, json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert set(result) == {"virtual_print"}
        assert result["virtual_print"]["limits"]["mode"] == "stress"
        wasm = dispatch_api_request("POST", ENDPOINT, json.dumps(body))
        assert wasm["status"] == 200
        assert json.loads(wasm["body_text"]) == result
        for invalid in (dict(mode="configured"), dict(mode="other"), dict(speed_mm_s=0),
                        dict(accel_mm_s2=None), dict(flow_mm3_s=1001), dict(speed_mm_s=True)):
            payload = {**body, **invalid}
            assert client.post(ENDPOINT, json=payload).status_code == 422
            assert dispatch_api_request("POST", ENDPOINT, json.dumps(payload))["status"] == 422
    assert not captures

"""Acceptance and analytical tests for the heated bed reachability contract (Rank 14)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from printsim.schema.materials import get_material
from printsim.schema.printer import PrinterSpec
from printsim.thermal.hotend import simulate_hotend_thermal

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
BEDSLINGER_YAML = EXAMPLES_DIR / "cartesian_bedslinger.yaml"


def test_bundled_and_direct_runs_preserve_automatic_and_explicit_bed_targets():
    from printsim.engine.evaluator import evaluate_printer
    from printsim.engine.manifest import build_run_manifest, replay_from_manifest

    digests = []
    for explicit_target, expected in [(None, 105.0), (60.0, 60.0)]:
        spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
        if explicit_target is not None:
            spec.bed.target_temp_c = explicit_target
        options = dict(filament_id="abs", include_advanced_analysis=False, part_fields=False)
        manifest = build_run_manifest(spec, bundle_spec=True, **options)
        digests.append(manifest.spec_digest)
        direct = evaluate_printer(spec, **options)
        replay = replay_from_manifest(manifest)
        for report in (direct, replay):
            assert report.thermal.bed_target_temp_c == report.thermal_structural.bed_target_temp_c == expected
            assert report.assembly.spec.bed.target_temp_c == expected
        assert replay.thermal.bed_heatup_time_100c_s == direct.thermal.bed_heatup_time_100c_s
        assert ("target_temp_c" in manifest.bundled_spec["bed"]) == (explicit_target is not None)
        assert ("target_temp_c" in direct.spec.model_dump()["bed"]) == (explicit_target is not None)
    assert digests[0] != digests[1]


def test_underpowered_bed_reports_unreachable_and_exposes_contract():
    """Rank 14 repro: 300x300 mm, 60 W bed targeting 100 C with ABS cannot reach target."""
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.bed.size_mm = (300.0, 300.0)
    spec.bed.heater_power_w = 60.0
    spec.bed.target_temp_c = 100.0

    th = simulate_hotend_thermal(spec, filament_id="abs")

    expected_eq_c = 25.0 + 60.0 / (14.0 * 0.09)  # 72.6190476... C
    assert th.bed_start_temp_c == pytest.approx(25.0)
    assert th.bed_target_temp_c == pytest.approx(100.0)
    assert th.bed_filament_target_temp_c == pytest.approx(105.0)
    assert th.bed_equilibrium_temp_c == pytest.approx(expected_eq_c, abs=1e-6)
    assert th.bed_target_temp_reachable is False
    assert th.bed_heatup_status == "unreachable"
    assert th.bed_heatup_time_100c_s is None
    assert th.bed_start_temp_c < th.bed_achieved_temp_c < th.bed_equilibrium_temp_c < th.bed_target_temp_c

    d = th.to_dict()
    assert d["bed_target_temp_c"] == pytest.approx(100.0)
    assert d["bed_filament_target_temp_c"] == pytest.approx(105.0)
    assert d["bed_start_temp_c"] == pytest.approx(25.0)
    assert d["bed_equilibrium_temp_c"] == pytest.approx(72.62, abs=0.01)
    assert d["bed_achieved_temp_c"] < 72.62
    assert d["bed_target_temp_reachable"] is False
    assert d["bed_heatup_status"] == "unreachable"
    assert d["bed_heatup_time_100c_s"] is None


@pytest.mark.parametrize(
    ("size_mm", "heater_power_w", "mass_g", "target_c"),
    [
        ((235.0, 235.0), 240.0, 1050.0, 60.0),
        ((235.0, 235.0), 240.0, 1050.0, 100.0),
        ((300.0, 300.0), 500.0, 1800.0, 110.0),
        ((350.0, 350.0), 750.0, 2400.0, 105.0),
    ],
)
def test_bed_heatup_matches_lumped_analytical_solution(
    size_mm: tuple[float, float],
    heater_power_w: float,
    mass_g: float,
    target_c: float,
):
    """When T_eq > T_target, finite warm-up time matches t = -(C/H) * ln((T_eq - T_target)/(T_eq - T_start))."""
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.bed.size_mm = size_mm
    spec.bed.heater_power_w = heater_power_w
    spec.bed.mass_g = mass_g
    spec.bed.target_temp_c = target_c

    th = simulate_hotend_thermal(spec, filament_id="abs")

    bed_mat = get_material(spec.bed.plate_material)
    c_bed = max((mass_g * 1e-3) * bed_mat.specific_heat_j_kgk, 10.0)
    area_m2 = (size_mm[0] * size_mm[1]) * 1e-6
    h_loss = 14.0 * area_m2
    t_start = th.bed_start_temp_c
    t_eq = t_start + heater_power_w / h_loss
    assert t_eq > target_c

    t_analytical = -(c_bed / h_loss) * math.log((t_eq - target_c) / (t_eq - t_start))

    assert th.bed_target_temp_reachable is True
    assert th.bed_heatup_status == "reached"
    assert th.bed_heatup_time_100c_s is not None
    assert th.bed_equilibrium_temp_c == pytest.approx(t_eq, rel=1e-9)
    assert th.bed_achieved_temp_c >= target_c
    # Forward Euler with dt = 0.5 s + single-step crossing discretization
    assert th.bed_heatup_time_100c_s == pytest.approx(t_analytical, rel=0.01, abs=1.0)


def test_bed_timeout_distinguished_from_unreachable():
    """Reachable bed (T_eq > T_target) that exceeds the 1200 s horizon reports timeout."""
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.bed.size_mm = (300.0, 300.0)
    # H = 14 * 0.09 = 1.26 W/K; at 100 C steady loss is 75 * 1.26 = 94.5 W
    spec.bed.heater_power_w = 100.0  # T_eq = 25 + 100/1.26 = 104.37 C > 100 C
    spec.bed.mass_g = 4000.0  # large thermal mass -> tau > 2800 s -> timeout > 1200 s
    spec.bed.target_temp_c = 100.0

    th = simulate_hotend_thermal(spec, filament_id="abs")

    assert th.bed_equilibrium_temp_c > 100.0
    assert th.bed_target_temp_reachable is True
    assert th.bed_heatup_status == "timeout"
    assert th.bed_heatup_time_100c_s is None
    assert th.bed_start_temp_c < th.bed_achieved_temp_c < 100.0 < th.bed_equilibrium_temp_c

    d = th.to_dict()
    assert d["bed_target_temp_reachable"] is True
    assert d["bed_heatup_status"] == "timeout"
    assert d["bed_heatup_time_100c_s"] is None


def test_explicit_yaml_bed_target_vs_omitted_filament_default(tmp_path: Path):
    """Explicit bed.target_temp_c in YAML is honored; omitted falls back to filament bed_temp_c."""
    base_spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    th_default = simulate_hotend_thermal(base_spec, filament_id="abs")
    assert th_default.bed_target_temp_c == pytest.approx(105.0)
    assert th_default.bed_filament_target_temp_c == pytest.approx(105.0)

    yaml_text = BEDSLINGER_YAML.read_text(encoding="utf-8") + "\n  target_temp_c: 85.0\n"
    custom_yaml = tmp_path / "bedslinger_explicit_bed.yaml"
    custom_yaml.write_text(yaml_text, encoding="utf-8")
    explicit_spec = PrinterSpec.from_yaml(custom_yaml)

    th_explicit = simulate_hotend_thermal(explicit_spec, filament_id="abs")
    assert th_explicit.bed_target_temp_c == pytest.approx(85.0)
    assert th_explicit.bed_filament_target_temp_c == pytest.approx(105.0)
    assert th_explicit.bed_heatup_status == "reached"
    assert th_explicit.bed_heatup_time_100c_s is not None
    assert th_default.bed_heatup_time_100c_s is not None
    assert th_explicit.bed_heatup_time_100c_s < th_default.bed_heatup_time_100c_s


def test_bed_already_at_or_below_ambient_reaches_in_zero_seconds():
    """Bed target at or below starting ambient temp is immediately reached in 0.0 s."""
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.toolhead.hotend.ambient_temp_c = 25.0
    spec.bed.target_temp_c = 25.0

    th = simulate_hotend_thermal(spec, filament_id="pla")
    assert th.bed_target_temp_reachable is True
    assert th.bed_heatup_status == "reached"
    assert th.bed_heatup_time_100c_s == pytest.approx(0.0)
    assert th.bed_achieved_temp_c == pytest.approx(25.0)
    assert th.bed_target_temp_c == pytest.approx(25.0)
    assert th.bed_filament_target_temp_c == pytest.approx(60.0)


def test_bed_target_temp_kwarg_override():
    """Explicit bed_target_temp_c kwarg overrides spec.bed.target_temp_c and filament default."""
    spec = PrinterSpec.from_yaml(BEDSLINGER_YAML)
    spec.bed.target_temp_c = 80.0

    th = simulate_hotend_thermal(spec, filament_id="abs", bed_target_temp_c=95.0)
    assert th.bed_target_temp_c == pytest.approx(95.0)
    assert th.bed_filament_target_temp_c == pytest.approx(105.0)
    assert th.bed_heatup_status == "reached"

"""Physics and schema tests for SubsystemIsolationSpec (Shaper Focus / Isolation)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from printsim.engine.evaluator import evaluate_printer
from printsim.schema import PrinterSpec, SubsystemIsolationSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_corexy() -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / "corexy_voron_style.yaml")


def test_default_isolation_is_noop_and_omitted_from_yaml() -> None:
    spec = _load_corexy()
    assert not spec.subsystem_isolation.is_active()
    assert spec.subsystem_isolation.active_rigid_subsystems() == []
    assert spec.subsystem_isolation.to_compact_dict() == {}
    yaml_out = spec.to_yaml()
    assert "subsystem_isolation" not in yaml_out

    # Coercing explicit None works cleanly
    reloaded = PrinterSpec.model_validate({**spec.model_dump(mode="json"), "subsystem_isolation": None})
    assert not reloaded.subsystem_isolation.is_active()


def test_compact_yaml_roundtrip_when_active() -> None:
    spec = _load_corexy()
    spec.subsystem_isolation = SubsystemIsolationSpec(rigid_belts=True, rigid_motors=True)
    yaml_out = spec.to_yaml()
    assert "subsystem_isolation:" in yaml_out
    assert "rigid_belts: true" in yaml_out
    assert "rigid_motors: true" in yaml_out
    assert "rigid_frame" not in yaml_out

    import yaml

    parsed = PrinterSpec.model_validate(yaml.safe_load(yaml_out))
    assert parsed.subsystem_isolation.rigid_belts is True
    assert parsed.subsystem_isolation.rigid_motors is True
    assert parsed.subsystem_isolation.rigid_frame is False


def test_rigid_belts_eliminates_belt_compliance_and_raises_shaper_freq() -> None:
    base_spec = _load_corexy()
    iso_spec = _load_corexy()
    iso_spec.subsystem_isolation.rigid_belts = True

    base = evaluate_printer(base_spec, include_advanced_analysis=False, part_fields=False)
    iso = evaluate_printer(iso_spec, include_advanced_analysis=False, part_fields=False)

    assert iso.modal_fea.shaper_x is not None and base.modal_fea.shaper_x is not None
    assert iso.modal_fea.shaper_y is not None and base.modal_fea.shaper_y is not None

    # Belt compliance share should collapse to ~0% and shaper freq should increase
    assert iso.modal_fea.shaper_x.compliance_share_pct["belt"] <= 0.2
    assert iso.modal_fea.shaper_y.compliance_share_pct["belt"] <= 0.2
    assert iso.modal_fea.shaper_x.effective_freq_hz > base.modal_fea.shaper_x.effective_freq_hz
    assert iso.modal_fea.shaper_y.effective_freq_hz > base.modal_fea.shaper_y.effective_freq_hz

    # Real moving masses are preserved
    assert iso.assembly.x_moving_mass_kg == pytest.approx(base.assembly.x_moving_mass_kg, rel=1e-6)
    assert iso.assembly.y_moving_mass_kg == pytest.approx(base.assembly.y_moving_mass_kg, rel=1e-6)

    # Motion limits report idealized subsystem and exclude belt from limiting factor
    assert iso.motion_limits is not None
    assert "belts" in iso.motion_limits["idealized_subsystems"]
    assert iso.motion_limits["accel_limiting_factor"] != "belt"
    assert any("ISOLATION MODE" in d for d in iso.diagnostics)


def test_rigid_motors_eliminates_motor_compliance_and_motor_accel_cap() -> None:
    base_spec = _load_corexy()
    # Set very low current so motors cap achievable accel on baseline
    base_spec.kinematics.xy_stepper.run_current_a = 0.45
    iso_spec = base_spec.model_copy(deep=True)
    iso_spec.subsystem_isolation.rigid_motors = True

    base = evaluate_printer(base_spec, include_advanced_analysis=False, part_fields=False)
    iso = evaluate_printer(iso_spec, include_advanced_analysis=False, part_fields=False)

    assert iso.modal_fea.shaper_x is not None and base.modal_fea.shaper_x is not None
    assert iso.modal_fea.shaper_x.compliance_share_pct["motor"] <= 0.2
    assert iso.motion_limits is not None
    assert "motors" in iso.motion_limits["idealized_subsystems"]
    assert iso.motion_limits["accel_limiting_factor"] != "motor"


def test_rigid_gantry_eliminates_bracket_and_gantry_compliance() -> None:
    base_spec = _load_corexy()
    iso_spec = _load_corexy()
    iso_spec.subsystem_isolation.rigid_gantry = True

    base = evaluate_printer(base_spec, include_advanced_analysis=False, part_fields=False)
    iso = evaluate_printer(iso_spec, include_advanced_analysis=False, part_fields=False)

    assert iso.modal_fea.shaper_x is not None
    assert iso.modal_fea.shaper_x.compliance_share_pct["bracket"] <= 0.2
    assert iso.static_fea.toolhead_stiffness_x_n_per_mm > base.static_fea.toolhead_stiffness_x_n_per_mm
    assert iso.static_fea.toolhead_stiffness_y_n_per_mm > base.static_fea.toolhead_stiffness_y_n_per_mm


def test_rigid_frame_raises_structural_stiffness_and_drops_feet_modes() -> None:
    base_spec = _load_corexy()
    base_spec.frame.feet_type = "rubber_pads"
    iso_spec = base_spec.model_copy(deep=True)
    iso_spec.subsystem_isolation.rigid_frame = True

    base = evaluate_printer(base_spec, include_advanced_analysis=False, part_fields=False)
    iso = evaluate_printer(iso_spec, include_advanced_analysis=False, part_fields=False)

    assert iso.static_fea.toolhead_stiffness_x_n_per_mm > base.static_fea.toolhead_stiffness_x_n_per_mm
    assert iso.modal_fea.mounting_dynamics is None


@pytest.mark.parametrize(
    "focus_key",
    ["rigid_frame", "rigid_gantry", "rigid_belts", "rigid_motors", "rigid_toolhead"],
)
def test_single_subsystem_focus_presets_produce_finite_results(focus_key: str) -> None:
    spec = _load_corexy()
    spec.subsystem_isolation = SubsystemIsolationSpec(
        rigid_frame=(focus_key != "rigid_frame"),
        rigid_gantry=(focus_key != "rigid_gantry"),
        rigid_belts=(focus_key != "rigid_belts"),
        rigid_motors=(focus_key != "rigid_motors"),
        rigid_toolhead=(focus_key != "rigid_toolhead"),
        rigid_bed=True,
    )
    rep = evaluate_printer(spec, include_advanced_analysis=False, part_fields=False)
    assert rep.modal_fea.shaper_x is not None
    assert rep.modal_fea.shaper_y is not None
    assert math.isfinite(rep.modal_fea.shaper_x.effective_freq_hz)
    assert math.isfinite(rep.modal_fea.shaper_y.effective_freq_hz)
    assert rep.modal_fea.shaper_x.effective_freq_hz > 0.0
    assert rep.modal_fea.shaper_y.effective_freq_hz > 0.0
    assert math.isfinite(rep.modal_fea.recommended_max_accel_mm_s2)
    assert rep.modal_fea.recommended_max_accel_mm_s2 > 0.0
    # High-frequency isolated peaks (>200 Hz) must expand the PSD & shaper search band
    # so the fitter notches the actual peak instead of reporting huge fake residual vibration.
    for g in (rep.modal_fea.shaper_graph_x, rep.modal_fea.shaper_graph_y):
        assert g is not None
        rec_cand = next((c for c in g.candidates if c.name == g.recommended_shaper), None)
        assert rec_cand is not None
        assert rec_cand.vibrations_pct <= 5.0

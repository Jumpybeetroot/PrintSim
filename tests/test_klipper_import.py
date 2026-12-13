"""Acceptance tests for Klipper printer.cfg & resonance import with field provenance (Rank 26)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from printsim.schema.klipper_import import (
    KlipperImportReport,
    import_klipper_config,
    parse_klipper_config_sections,
)
from printsim.schema.printer import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"

SAMPLE_VORON_COREXY_CFG = """
# Voron Trident 350mm custom build
[printer]
kinematics: corexy
max_velocity: 550
max_accel: 12000
max_z_velocity: 20
max_z_accel: 350
square_corner_velocity: 8.0

[stepper_x]
position_max: 350
rotation_distance: 48   # 24T GT2 pulley
microsteps: 32

[stepper_y]
position_max: 350
rotation_distance: 48
microsteps: 32

[stepper_z]
position_max: 300
rotation_distance: 4
microsteps: 16

[tmc5160 stepper_x]
run_current: 1.8

[tmc5160 stepper_y]
run_current: 1.8

[tmc2209 stepper_z]
run_current: 0.85

[extruder]
nozzle_diameter: 0.600
filament_diameter: 1.750
pressure_advance: 0.032

[input_shaper]
shaper_type_x: mzv
shaper_freq_x: 62.4
damping_ratio_x: 0.055
shaper_type_y: mzv
shaper_freq_y: 48.2
damping_ratio_y: 0.060
"""

SAMPLE_SHAPER_CONSOLE = """
Calculating the best input shaper parameters for x axis
Fitted shaper 'zv' frequency = 68.4 Hz (vibrations = 5.1%, smoothing ~= 0.041)
To avoid too much smoothing with 'zv', suggested max_accel <= 18500 mm/sec^2
Fitted shaper 'mzv' frequency = 66.0 Hz (vibrations = 0.2%, smoothing ~= 0.047)
To avoid too much smoothing with 'mzv', suggested max_accel <= 12800 mm/sec^2
Fitted shaper 'ei' frequency = 79.2 Hz (vibrations = 0.0%, smoothing ~= 0.052)
To avoid too much smoothing with 'ei', suggested max_accel <= 11700 mm/sec^2
Recommended shaper_type_x = mzv, shaper_freq_x = 66.0 Hz

Calculating the best input shaper parameters for y axis
Fitted shaper 'zv' frequency = 52.0 Hz (vibrations = 8.4%, smoothing ~= 0.068)
To avoid too much smoothing with 'zv', suggested max_accel <= 10500 mm/sec^2
Fitted shaper 'mzv' frequency = 48.2 Hz (vibrations = 0.4%, smoothing ~= 0.088)
To avoid too much smoothing with 'mzv', suggested max_accel <= 6800 mm/sec^2
Recommended shaper_type_y = mzv, shaper_freq_y = 48.2 Hz
"""


def _load_trident_base() -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_trident_300.yaml")


def test_import_voron_corexy_extracts_units_diff_and_provenance() -> None:
    base = _load_trident_base()
    base_snapshot = base.model_dump()

    report = import_klipper_config(
        SAMPLE_VORON_COREXY_CFG,
        base,
        resonance_summary=SAMPLE_SHAPER_CONSOLE,
        weighed_fields={"toolhead.total_mass_g": 365.0},
        owner_entered_fields={"gantry.belt.pretension_n": 16.5},
    )

    assert isinstance(report, KlipperImportReport)
    # Base spec must never be mutated in place.
    assert base.model_dump() == base_snapshot

    spec = report.proposed_spec
    assert spec.architecture == "corexy"
    assert spec.kinematics.build_volume_mm == (350.0, 350.0, 300.0)
    assert spec.kinematics.max_velocity_mm_s == 550.0
    assert spec.kinematics.max_accel_mm_s2 == 12000.0
    assert spec.kinematics.max_z_velocity_mm_s == 20.0
    assert spec.kinematics.max_z_accel_mm_s2 == 350.0
    assert spec.kinematics.square_corner_velocity_mm_s == 8.0
    assert spec.kinematics.xy_stepper.run_current_a == 1.8
    assert spec.kinematics.z_stepper.run_current_a == 0.85
    assert spec.kinematics.input_shaper == "mzv"
    assert spec.gantry.belt.pulley_teeth == 24
    assert spec.toolhead.hotend.nozzle_diameter_mm == 0.6
    assert spec.toolhead.extruder.filament_diameter_mm == 1.75
    assert spec.toolhead.total_mass_g == 365.0
    assert spec.gantry.belt.pretension_n == 16.5

    # Reviewable spec diff has explicit before/after, units, and provenance.
    diff_by_path = {entry.field_path: entry for entry in report.spec_diff}
    assert diff_by_path["kinematics.max_accel_mm_s2"].before == 7500.0
    assert diff_by_path["kinematics.max_accel_mm_s2"].after == 12000.0
    assert diff_by_path["kinematics.max_accel_mm_s2"].unit == "mm/s^2"
    assert diff_by_path["kinematics.max_accel_mm_s2"].provenance == "config_imported"
    assert diff_by_path["kinematics.max_accel_mm_s2"].source_section == "[printer]"
    assert diff_by_path["kinematics.max_accel_mm_s2"].source_key == "max_accel"

    assert diff_by_path["gantry.belt.pulley_teeth"].before == 20
    assert diff_by_path["gantry.belt.pulley_teeth"].after == 24
    assert diff_by_path["gantry.belt.pulley_teeth"].unit == "teeth"
    assert diff_by_path["gantry.belt.pulley_teeth"].provenance == "config_imported"

    assert diff_by_path["toolhead.total_mass_g"].provenance == "weighed"
    assert diff_by_path["gantry.belt.pretension_n"].provenance == "owner_entered"

    # Non-spec parsed Klipper settings are preserved with explicit units & provenance.
    assert report.extra_config_fields["extruder.pressure_advance_s"].value == 0.032
    assert report.extra_config_fields["extruder.pressure_advance_s"].unit == "s"
    assert report.extra_config_fields["extruder.pressure_advance_s"].provenance == "config_imported"
    assert report.extra_config_fields["stepper_x.microsteps"].value == 32
    assert report.extra_config_fields["stepper_z.microsteps"].value == 16
    assert report.extra_config_fields["stepper_x.rotation_distance_mm"].value == 48.0

    # All 5 provenance tags are explicitly represented on their respective fields.
    prov = report.field_provenance
    assert prov["toolhead.total_mass_g"].provenance == "weighed"
    assert prov["gantry.belt.pretension_n"].provenance == "owner_entered"
    assert prov["kinematics.max_accel_mm_s2"].provenance == "config_imported"
    assert prov["measured_resonance.x.recommended_freq_hz"].provenance == "auto_fitted"
    assert prov["bed.mass_g"].provenance == "kit_default"
    assert prov["frame.profile"].provenance == "kit_default"
    assert prov["kinematics.xy_stepper.supply_voltage_v"].provenance == "kit_default"

    # Configured [input_shaper] is strictly distinguished from measured resonance.
    assert report.configured_shaper.present is True
    assert report.configured_shaper.is_measured is False
    assert report.configured_shaper.provenance == "config_imported"
    assert report.configured_shaper.x is not None
    assert report.configured_shaper.x.shaper_freq_hz == 62.4
    assert report.configured_shaper.x.damping_ratio == 0.055

    assert report.measured_resonance.present is True
    assert report.measured_resonance.is_measured is True
    assert report.measured_resonance.provenance == "auto_fitted"
    assert report.measured_resonance.x is not None
    assert report.measured_resonance.x.recommended_shaper == "MZV"
    assert report.measured_resonance.x.recommended_freq_hz == 66.0
    assert "EI" in report.measured_resonance.x.fitted_shapers

    # Comparison catches the 3.6 Hz discrepancy between configured X (62.4 Hz) and measured X (66.0 Hz).
    cmp_x = report.shaper_comparison["x"]
    assert cmp_x.configured_freq_hz == 62.4
    assert cmp_x.measured_recommended_freq_hz == 66.0
    assert cmp_x.type_matches is True
    assert cmp_x.freq_delta_hz == -3.6
    assert any("differs from measured recommendation" in w for w in report.warnings)

    # No timestamp was invented from absent metadata.
    assert report.timestamp_inferred is False
    assert report.measured_resonance.recorded_timestamp is None
    assert report.measured_resonance.x.recorded_timestamp is None
    omitted_paths = {o.field_path for o in report.omitted_fields}
    assert "measured_resonance.recorded_timestamp" in omitted_paths
    assert "bed.mass_g" in omitted_paths
    assert "gantry.drive_mode" in omitted_paths
    # Weighed/owner-entered fields are NOT listed as omitted hardware defaults.
    assert "toolhead.total_mass_g" not in omitted_paths
    assert "gantry.belt.pretension_n" not in omitted_paths


def test_configured_shaper_without_resonance_is_never_treated_as_measured() -> None:
    base = _load_trident_base()
    minimal_cfg = """
[printer]
kinematics: corexy
max_accel: 9000

[input_shaper]
shaper_type_x: ei
shaper_freq_x: 58.0
shaper_type_y: mzv
shaper_freq_y: 44.5
"""
    report = import_klipper_config(minimal_cfg, base)

    assert report.configured_shaper.present is True
    assert report.configured_shaper.is_measured is False
    assert report.configured_shaper.x is not None and report.configured_shaper.x.shaper_freq_hz == 58.0
    assert report.configured_shaper.y is not None and report.configured_shaper.y.shaper_freq_hz == 44.5

    # No measured resonance was provided -> must remain absent and explicitly omitted.
    assert report.measured_resonance.present is False
    assert report.measured_resonance.x is None
    assert report.measured_resonance.y is None
    assert report.shaper_comparison == {}
    assert report.timestamp_inferred is False

    # Different X/Y shaper types -> keep base preset kinematics.input_shaper and emit warning.
    assert report.proposed_spec.kinematics.input_shaper == base.kinematics.input_shaper
    assert any("different shaper types" in w for w in report.warnings)

    # Absent config keys and hardware fields are explicitly reported with zero fabricated assertions.
    omitted_paths = {o.field_path for o in report.omitted_fields}
    for expected_absent in (
        "kinematics.max_velocity_mm_s",
        "kinematics.square_corner_velocity_mm_s",
        "kinematics.xy_stepper.run_current_a",
        "kinematics.z_stepper.run_current_a",
        "toolhead.hotend.nozzle_diameter_mm",
        "extruder.pressure_advance_s",
        "measured_resonance.x",
        "measured_resonance.y",
        "toolhead.total_mass_g",
        "gantry.belt.pretension_n",
        "gantry.drive_mode",
    ):
        assert expected_absent in omitted_paths

    # Inherited fields remain kit_default.
    assert report.field_provenance["toolhead.total_mass_g"].provenance == "kit_default"
    assert report.field_provenance["gantry.belt.pretension_n"].provenance == "kit_default"
    assert report.field_provenance["kinematics.xy_stepper.run_current_a"].provenance == "kit_default"


def test_save_config_override_and_calibration_csv_header_import() -> None:
    base = _load_trident_base()
    cfg_with_save_config = """
[printer]
kinematics: corexy
max_velocity: 400
max_accel: 8500

[input_shaper]
shaper_type_x: zv
shaper_freq_x: 50.0

#*# <---------------------- SAVE_CONFIG ---------------------->
#*# DO NOT EDIT THIS BLOCK OR BELOW. The contents are auto-generated.
#*#
#*# [input_shaper]
#*# shaper_type_x = mzv
#*# shaper_freq_x = 55.4
#*# shaper_type_y = mzv
#*# shaper_freq_y = 43.2
"""
    csv_header = (
        "freq,psd_x,psd_y,psd_z,psd_xyz,shapers:,zv(59.0),mzv(55.4),ei(68.2),2hump_ei(81.0)\n"
        "5.0,1.2e+01,2.0e+00,1.0e+00,1.5e+01,0.0,0.99,0.98,0.97,0.96\n"
    )
    sections, _ = parse_klipper_config_sections(cfg_with_save_config)
    assert sections["input_shaper"]["shaper_freq_x"][0] == "55.4"
    assert "SAVE_CONFIG" in sections["input_shaper"]["shaper_freq_x"][1]

    report = import_klipper_config(
        cfg_with_save_config,
        base,
        resonance_summary=csv_header,
        resonance_axis="x",
    )

    assert report.configured_shaper.x is not None
    assert report.configured_shaper.x.shaper_type == "mzv"
    assert report.configured_shaper.x.shaper_freq_hz == 55.4
    assert report.configured_shaper.is_measured is False
    assert report.configured_shaper.provenance == "config_imported"

    assert report.measured_resonance.present is True
    assert report.measured_resonance.x is not None
    assert report.measured_resonance.x.source_format == "calibration_csv"
    assert report.measured_resonance.x.fitted_shapers["MZV"].freq_hz == 55.4
    assert report.measured_resonance.x.fitted_shapers["EI"].freq_hz == 68.2
    assert report.measured_resonance.is_measured is True
    assert report.measured_resonance.provenance == "auto_fitted"


def test_cartesian_separate_xy_tmc_currents_and_malformed_values() -> None:
    base = PrinterSpec(name="Test Bedslinger", architecture="cartesian_bedslinger")
    cfg = """
[printer]
kinematics: cartesian
max_accel: not_a_number
max_velocity: 300

[tmc2209 stepper_x]
run_current: 0.9
[tmc2209 stepper_y]
run_current: 1.25
"""
    report = import_klipper_config(cfg, base)
    assert report.proposed_spec.architecture == "cartesian_bedslinger"
    assert report.proposed_spec.kinematics.max_velocity_mm_s == 300.0
    # Malformed max_accel warns and retains kit_default.
    assert report.proposed_spec.kinematics.max_accel_mm_s2 == base.kinematics.max_accel_mm_s2
    assert report.field_provenance["kinematics.max_accel_mm_s2"].provenance == "kit_default"
    assert any("Could not parse float" in w for w in report.warnings)

    # Separate X and Y currents map onto xy_stepper and y_stepper on Cartesian.
    assert report.proposed_spec.kinematics.xy_stepper.run_current_a == 0.9
    assert report.proposed_spec.kinematics.y_stepper is not None
    assert report.proposed_spec.kinematics.y_stepper.run_current_a == 1.25


def test_tmc4671_peak_run_current_converts_to_rms_and_sets_foc_drive() -> None:
    """Klipper/Kalico [tmc4671] run_current is peak phase current; import divides by sqrt(2)."""
    import math

    base = PrinterSpec(name="Test CoreXY", architecture="corexy")
    cfg = """
[printer]
kinematics: corexy
max_velocity: 600
max_accel: 25000

[tmc4671 stepper_x]
run_current: 3.5

[tmc4671 stepper_y]
run_current: 3.5

[tmc2209 stepper_z]
run_current: 0.9
"""
    report = import_klipper_config(cfg, base)
    spec = report.proposed_spec
    assert spec.kinematics.drive_type == "foc_servo"
    assert math.isclose(spec.kinematics.xy_stepper.run_current_a, 3.5 / math.sqrt(2.0), rel_tol=1e-9)
    # Standard RMS TMC driver on Z stays unscaled.
    assert math.isclose(spec.kinematics.z_stepper.run_current_a, 0.9, rel_tol=1e-9)
    prov = report.field_provenance["kinematics.xy_stepper.run_current_a"]
    assert prov.provenance == "config_imported"
    assert "peak" in prov.note.lower() and "sqrt(2)" in prov.note

    # High peak currents up to ~11.3 A peak (8.0 A RMS) are valid for tmc4671,
    # whereas out-of-range low peak current (< 0.141 A peak = 0.1 A RMS) is rejected.
    cfg_hi = "[tmc4671 stepper_x]\nrun_current: 10.0\n"
    rep_hi = import_klipper_config(cfg_hi, base)
    assert math.isclose(
        rep_hi.proposed_spec.kinematics.xy_stepper.run_current_a, 10.0 / math.sqrt(2.0), rel_tol=1e-9
    )
    cfg_lo = "[tmc4671 stepper_x]\nrun_current: 0.12\n"
    rep_lo = import_klipper_config(cfg_lo, base)
    assert any("Ignoring out-of-range" in w for w in rep_lo.warnings)
    assert rep_lo.proposed_spec.kinematics.xy_stepper.run_current_a == base.kinematics.xy_stepper.run_current_a


def test_klipper_import_is_pyodide_wasm_safe() -> None:
    """Verify klipper_import runs without optional native/web or heavy scientific packages."""
    probe = (
        "import json, sys\n"
        "for pkg in (\n"
        "    'trimesh', 'ezdxf', 'httpx', 'fastapi', 'uvicorn', 'typer', 'rich',\n"
        "    'build123d', 'gmsh', 'pymoo', 'matplotlib', 'scipy', 'numpy',\n"
        "    '_multiprocessing', 'sqlite3', 'fcntl', 'termios',\n"
        "):\n"
        "    sys.modules[pkg] = None\n"
        "from printsim.schema.klipper_import import import_klipper_config\n"
        "from printsim.schema.printer import PrinterSpec\n"
        "rep = import_klipper_config('[printer]\\nkinematics: corexy\\nmax_accel: 9500\\n', PrinterSpec())\n"
        "payload = json.loads(rep.model_dump_json())\n"
        "assert payload['proposed_spec']['kinematics']['max_accel_mm_s2'] == 9500.0\n"
        "assert payload['timestamp_inferred'] is False\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"WASM-safety probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_smoother_frequency_precedence_unknown_shaper_and_duplicate_sections() -> None:
    report = import_klipper_config("""
[input_shaper]
shaper_type_x: smooth_flatness
shaper_freq_x: 90
smoother_freq_x: 120
shaper_type_y: vendor_custom
shaper_freq_y: 85
[input_shaper]
shaper_freq_y: 87
""", _load_trident_base())
    assert report.configured_shaper.x.shaper_freq_hz == 120
    assert report.configured_shaper.y.shaper_freq_hz == 87
    assert report.field_provenance["configured_shaper.x.shaper_freq_hz"].source_key == "smoother_freq_x"
    assert any("Duplicate section" in w for w in report.warnings)
    assert any("Unsupported" in w and "vendor_custom" in w for w in report.warnings)
    assert any("Both frequency" in w for w in report.warnings)


def test_kalico_followers_must_form_two_matching_pairs_to_propose_awd() -> None:
    base = _load_trident_base()
    base.gantry.drive_mode = "2wd"
    cfg = "[printer]\nkinematics: corexy\n"
    for axis, belt in (("x", "a"), ("y", "b")):
        cfg += f"""
[stepper_{axis}]
[kalico_follower_stepper stepper_{axis}1]
kinematics: corexy
axis: {belt}
[tmc4671 stepper_{axis}]
[tmc4671 stepper_{axis}1]
[tmc4671_sync loop_{belt}]
leader: stepper_{axis}
follower: stepper_{axis}1
follower_stepper: stepper_{axis}1
sync_mode: position_equalizer
ff_source: host_table
"""
        report = import_klipper_config(cfg, base)
        if axis == "x":
            assert report.proposed_spec.gantry.drive_mode == "2wd"
            assert any("Unresolved AWD" in w for w in report.warnings)
    assert report.proposed_spec.gantry.drive_mode == "awd"
    assert report.proposed_spec.kinematics.awd_sync_mode == "position_equalizer"
    assert report.proposed_spec.kinematics.foc_ff_source == "host_table"
    assert report.field_provenance["gantry.drive_mode"].provenance == "config_imported"
    mismatch = import_klipper_config(cfg.replace("axis: b", "axis: a"), base)
    assert mismatch.proposed_spec.gantry.drive_mode == "2wd"
    assert any("Unresolved AWD" in w for w in mismatch.warnings)
    assert base.gantry.drive_mode == "2wd"


def test_independent_feedforward_import_preserves_zero_i_and_both_driver_roles() -> None:
    base = _load_trident_base()
    base.gantry.drive_mode = "awd"
    base.kinematics.servo_vel_integrator = True
    base.kinematics.awd_sync_mode = "position_equalizer"
    cfg = """
[printer]
kinematics: corexy
[stepper_x]
[stepper_y]
[tmc4671 stepper_x]
foc_PID_VELOCITY_I: 0
[tmc4671 stepper_y]
foc_PID_VELOCITY_I: 0
[tmc4671_sync xy]
leader: stepper_x
follower: stepper_y
sync_mode: feedforward
ff_source: host_table
"""
    imported = import_klipper_config(cfg, base).proposed_spec
    assert imported.gantry.drive_mode == "2wd"
    assert imported.kinematics.awd_sync_mode == "none"
    assert imported.kinematics.foc_ff_source == "host_table"
    assert imported.kinematics.servo_vel_integrator is False
    incomplete = import_klipper_config(cfg.replace("ff_source: host_table", ""), base)
    assert incomplete.proposed_spec.gantry.drive_mode == "awd"
    assert any("Unresolved independent" in warning for warning in incomplete.warnings)
    mixed = import_klipper_config(cfg.replace("VELOCITY_I: 0", "VELOCITY_I: 1", 1), base)
    assert mixed.proposed_spec.kinematics.servo_vel_integrator is False
    assert any("mixed velocity" in warning for warning in mixed.warnings)

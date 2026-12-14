"""Tests for PrintDB integration (hardware catalogs, materials, profiles, Z-drives, bed mounts, and physics constants)."""

from __future__ import annotations

import pytest

from printsim.fea.components import _G_ACC, _RAIL_BLOCK_MASS_G, _RAIL_CARRIAGE_CATALOG
from printsim.fea.klipper_shaper import DEFAULT_SHAPER_DAMPING_RATIO, EI_SHAPER_VIB_TOL
from printsim.schema import printer
from printsim.schema import (
    BED_MOUNT_CATALOG,
    BELT_CATALOG,
    HOTEND_CATALOG,
    MATERIAL_CATALOG,
    PROFILE_CATALOG,
    STEPPER_CATALOG,
    TOOLHEAD_BOARD_CATALOG,
    Z_DRIVE_MECHANISM_CATALOG,
    get_printdb,
    get_printdb_status,
    is_printdb_available,
)
from printsim.schema.printdb_bridge import (
    FILAMENT_PRINTDB_MAP,
    MATERIAL_PRINTDB_MAP,
    PROFILE_PRINTDB_MAP,
    get_record_specs,
    get_reference_constant,
    interlayer_modulus_ratio,
)
from printsim.thermal.filaments import FILAMENT_CATALOG


def test_printdb_status_shape() -> None:
    status = get_printdb_status()
    assert isinstance(status["available"], bool)
    if status["available"]:
        assert status["root"] is not None
    else:
        assert status["root"] is None


def test_reference_constant_fallback() -> None:
    val = get_reference_constant("references/does-not-exist", "missing_key", 42.5)
    assert val == pytest.approx(42.5)


def test_physics_constants_present() -> None:
    assert _G_ACC == pytest.approx(9.80665)
    assert DEFAULT_SHAPER_DAMPING_RATIO == pytest.approx(0.1)
    assert EI_SHAPER_VIB_TOL == pytest.approx(0.05)


def test_printdb_hydrated_catalogs_when_available() -> None:
    if not is_printdb_available():
        pytest.skip("PrintDB repository not accessible in this sandbox")

    db = get_printdb()
    assert db is not None

    # Every single stepper motor in STEPPER_CATALOG is backed by PrintDB
    for key, entry in STEPPER_CATALOG.items():
        assert "printdb_id" in entry, f"Stepper {key!r} missing printdb_id"
    assert STEPPER_CATALOG["ldo_2504ac"]["printdb_id"] == "components/motors/ldo-42sth48-2504ac"
    assert STEPPER_CATALOG["excit3d_max"]["printdb_id"] == "components/motors/excit3d-max-ol"
    assert STEPPER_CATALOG["isik_ouroboros"]["printdb_id"] == "components/motors/isik-tech-ouroboros-encstp"
    assert STEPPER_CATALOG["wd_drive_stp_42_47_60"]["printdb_id"] == "components/motors/wd-drive-stp-42-47-60"
    assert STEPPER_CATALOG["nanotec_sc4118l1804_eno05k"]["printdb_id"] == "components/motors/nanotec-sc4118l1804-eno05k"
    assert STEPPER_CATALOG["wd_drive_stp_42_47_60"]["holding_torque_nm"] == pytest.approx(0.60)
    assert STEPPER_CATALOG["wd_drive_stp_42_47_60"]["phase_resistance_ohm"] == pytest.approx(0.9)
    assert STEPPER_CATALOG["wd_drive_stp_42_47_60"]["inductance_mh"] == pytest.approx(1.6)
    assert STEPPER_CATALOG["wd_drive_stp_42_47_60"]["rotor_inertia_kg_m2"] == pytest.approx(7.2e-6)
    assert STEPPER_CATALOG["ldo_2504ac"]["motor_mass_g"] == pytest.approx(350.0)
    assert STEPPER_CATALOG["ldo_2504ac"]["holding_torque_nm"] == pytest.approx(0.55)

    # Every single belt in BELT_CATALOG is backed by PrintDB
    for key, entry in BELT_CATALOG.items():
        assert "printdb_id" in entry, f"Belt {key!r} missing printdb_id"
    assert BELT_CATALOG["gt2_6mm"]["printdb_id"] == "components/belts/gates-2gt-6mm-ll"
    assert BELT_CATALOG["gt2_12mm"]["printdb_id"] == "components/belts/gates-2gt-12mm-ll"
    assert BELT_CATALOG["at3_gen3_16mm"]["printdb_id"] == "components/belts/contitech-at3-gen3-16mm"

    # Every single hotend in HOTEND_CATALOG is backed by PrintDB
    for key, entry in HOTEND_CATALOG.items():
        assert "printdb_id" in entry, f"Hotend {key!r} missing printdb_id"
    assert HOTEND_CATALOG["e3d_revo_voron"]["printdb_id"] == "components/hotends/e3d-revo-voron"
    assert HOTEND_CATALOG["chube_compact"]["printdb_id"] == "components/hotends/lukes-lab-chube-compact"
    assert HOTEND_CATALOG["chube_compact"]["structural_stiffness_n_per_mm"] == pytest.approx(2975.0)
    assert HOTEND_CATALOG["tricorn_long"]["printdb_id"] == "components/hotends/tricorn-long"

    # Every Z-drive, bed mount, and non-sentinel toolhead board in PrintSim is backed by PrintDB
    for key, entry in Z_DRIVE_MECHANISM_CATALOG.items():
        assert "printdb_id" in entry, f"Z-drive {key!r} missing printdb_id"
    for key, entry in BED_MOUNT_CATALOG.items():
        assert "printdb_id" in entry, f"Bed mount {key!r} missing printdb_id"
    for key, entry in TOOLHEAD_BOARD_CATALOG.items():
        if key == "none":
            continue
        assert "printdb_id" in entry, f"Toolhead board {key!r} missing printdb_id"
    assert TOOLHEAD_BOARD_CATALOG["nitehawk_sb"]["printdb_id"] == "components/boards/ldo-nitehawk-sb"
    assert TOOLHEAD_BOARD_CATALOG["ebb36"]["printdb_id"] == "components/boards/btt-ebb36-v1-2"
    assert TOOLHEAD_BOARD_CATALOG["fly_sht36_v3"]["printdb_id"] == "components/boards/mellow-fly-sht36-v3"
    from printsim.schema import Z_PROBE_CATALOG

    assert Z_PROBE_CATALOG["beacon_revh"]["printdb_id"] == "components/sensors/beacon-rev-h"
    assert Z_PROBE_CATALOG["beacon_revh"]["probe_mass_g"] == pytest.approx(3.3)
    assert Z_PROBE_CATALOG["cartographer_v3"]["printdb_id"] == "components/sensors/cartographer-3d-v3"
    assert Z_PROBE_CATALOG["cartographer_low_profile"]["printdb_id"] == "components/sensors/cartographer-3d-v4"
    assert db.get("references/dynamics/toolhead-board-umbilical-and-issue-dynamics").specs["raynard_v24_350_x_peak2_hz"] == pytest.approx(126.1)

    # Linear rails hydrated from PrintDB
    assert _RAIL_BLOCK_MASS_G["mgn12_rail"] == (pytest.approx(34.0), pytest.approx(54.0))
    assert _RAIL_CARRIAGE_CATALOG["mgn12_rail"][6] == pytest.approx(3720.0)
    assert _RAIL_BLOCK_MASS_G["mgn9_rail"] == (pytest.approx(16.0), pytest.approx(26.0))
    assert _RAIL_BLOCK_MASS_G["mgn15_rail"] == (pytest.approx(59.0), pytest.approx(92.0))
    assert _RAIL_BLOCK_MASS_G["hgh15_rail"][0] == pytest.approx(180.0)

    # Materials, profiles & filaments hydrated from PrintDB
    al = MATERIAL_CATALOG["aluminum_6061_t6"]
    assert al.youngs_modulus_pa == pytest.approx(68.9e9)
    assert al.yield_strength_pa == pytest.approx(276.0e6)
    assert MATERIAL_CATALOG["ppa_cf_printed"].youngs_modulus_pa == pytest.approx(10.8e9)
    # ACM / Dibond: the PrintDB record carries the 3 mm homogenised values of PrintSim's sandwich section
    acm = MATERIAL_CATALOG["acm_dibond"]
    acm_sec = acm.sandwich
    assert acm_sec is not None
    t_ref = acm_sec.reference_thickness_m
    assert acm.youngs_modulus_pa == pytest.approx(acm_sec.membrane_stiffness_n_m(t_ref) / t_ref, rel=1e-6)
    assert acm.density_kg_m3 == pytest.approx(1270.0)
    assert acm.yield_strength_pa == pytest.approx(acm_sec.skin_yield_strength_pa)
    assert acm.thermal_conductivity_w_mk == pytest.approx(
        t_ref / acm_sec.thermal_resistance_m2k_w(t_ref), rel=1e-6
    )
    acm_si = get_record_specs("materials/acm-dibond-panel", si=True)
    assert acm_si is not None
    assert acm_si["flexural_modulus_pa"] == pytest.approx(
        acm_sec.equivalent_flexural_modulus_pa(t_ref), rel=0.01
    )
    assert acm_si["shear_modulus_pa"] == pytest.approx(acm.effective_shear_modulus_pa, rel=1e-3)
    assert acm_si["damping_ratio"] == pytest.approx(acm.damping_ratio)
    assert PROFILE_CATALOG["cf_tube_20x20_carbonara"].area_m2 == pytest.approx(1.257e-4, rel=1e-2)
    assert FILAMENT_CATALOG["pla"].density_kg_m3 == pytest.approx(1240.0)
    assert FILAMENT_CATALOG["abs"].density_kg_m3 == pytest.approx(1040.0)
    assert FILAMENT_CATALOG["tpu_95a"].density_kg_m3 == pytest.approx(1210.0)

    # Direct SI record helper
    motor_si = get_record_specs("components/motors/ldo-42sth48-2504ac", si=True)
    assert motor_si is not None
    assert motor_si["mass_kg"] == pytest.approx(0.35)
    assert motor_si["phase_inductance_h"] == pytest.approx(0.0015)

    # New physics references & assemblies queryable in PrintDB
    assert db.get("assemblies/gantries/carbonara-300-cf-x-beam-kit").specs["dressed_mass_g"] == pytest.approx(121.0)
    assert db.get("assemblies/toolheads/microwaved-bowden-chube-v1").specs["dressed_mass_g"] == pytest.approx(225.0)
    assert db.get("references/dynamics/empirical-printer-shaper-benchmarks").specs["voron_trident_300_x_mzv_hz"] == pytest.approx(52.5)


def test_interlayer_modulus_ratio_from_record_fields() -> None:
    # A generic grade's representative ratio wins; a vendor sheet's Z / X-Y modulus is the fallback.
    assert interlayer_modulus_ratio({"z_modulus_ratio": 0.5, "z_tensile_modulus_pa": 1e9, "tensile_modulus_pa": 4e9}) == 0.5
    assert interlayer_modulus_ratio({"z_tensile_modulus_pa": 1.96e9, "tensile_modulus_pa": 2.2e9}) == pytest.approx(0.891, abs=1e-3)
    assert interlayer_modulus_ratio({"tensile_modulus_pa": 2.2e9}) is None


def test_printed_layer_ratio_comes_from_printdb_datasheets() -> None:
    if not is_printdb_available():
        pytest.skip("PrintDB repository not accessible in this sandbox")
    import printsim.schema.materials as materials_module

    catalog_src = open(materials_module.__file__, encoding="utf-8").read()
    # Vendor sheets publish X-Y and Z moduli from one specimen series (ISO 527).
    assert interlayer_modulus_ratio(get_record_specs("materials/bambu-abs", si=True)) == pytest.approx(1960 / 2200)
    assert interlayer_modulus_ratio(get_record_specs("materials/bambu-ppa-cf", si=True)) == pytest.approx(4300 / 11800)
    for key in ("abs_printed", "pet_cf_printed", "ppa_cf_printed", "pps_cf_printed", "pa12_cf_printed"):
        si = get_record_specs(MATERIAL_PRINTDB_MAP[key], si=True)
        expected = interlayer_modulus_ratio(si)
        assert expected is not None, f"{MATERIAL_PRINTDB_MAP[key]} has no z_modulus_ratio"
        assert MATERIAL_CATALOG[key].e3_ratio == pytest.approx(expected)
        # The built-in fallback (CI, Pyodide) must give the same number as the PrintDB path.
        block = catalog_src.split(f'id="{key}"', 1)[1].split("is_printed_polymer", 1)[0]
        assert f"e3_ratio={expected:g}," in block, f"{key} fallback e3_ratio != PrintDB {expected}"
    # Unfilled ABS keeps most of its modulus across layers; short carbon fibre roughly halves it.
    assert MATERIAL_CATALOG["abs_printed"].e3_ratio > 0.85
    assert MATERIAL_CATALOG["ppa_cf_printed"].e3_ratio < 0.5


def test_pa12_cf_modulus_and_layer_ratio_trace_to_one_datasheet() -> None:
    """No PA12-CF15 sheet gives printed X-Y and Z moduli, so both come from Fiberon PA12-CF10 TDS V1.1."""
    if not is_printdb_available():
        pytest.skip("PrintDB repository not accessible in this sandbox")
    import printsim.schema.materials as materials_module
    import printsim.thermal.filaments as filaments_module

    sheet = get_record_specs("materials/polymaker-fiberon-pa12-cf10", si=True)
    assert sheet["tensile_modulus_pa"] == pytest.approx(3311.2e6)
    assert interlayer_modulus_ratio(sheet) == pytest.approx(1806.6 / 3311.2)
    generic = get_record_specs(MATERIAL_PRINTDB_MAP["pa12_cf_printed"], si=True)
    assert generic["tensile_modulus_pa"] == pytest.approx(sheet["tensile_modulus_pa"])
    assert interlayer_modulus_ratio(generic) == pytest.approx(round(interlayer_modulus_ratio(sheet), 2))
    assert MATERIAL_CATALOG["pa12_cf_printed"].youngs_modulus_pa == pytest.approx(3311.2e6)
    assert FILAMENT_CATALOG["pa12_cf"].youngs_modulus_pa == pytest.approx(3311.2e6)
    # Built-in fallbacks (CI, Pyodide) carry the same modulus as the PrintDB path.
    for module, key in ((materials_module, "pa12_cf_printed"), (filaments_module, "pa12_cf")):
        src = open(module.__file__, encoding="utf-8").read()
        block = src.split(f'id="{key}"', 1)[1]
        fallback_e = float(block.split("youngs_modulus_pa=", 1)[1].split(",", 1)[0])
        assert fallback_e == pytest.approx(generic["tensile_modulus_pa"]), f"{key} fallback E != PrintDB"


def test_printdb_catalog_parity_and_community_provenance() -> None:
    """Enforce that every PrintSim catalog item is backed by a tracked community record in PrintDB/data/."""
    if not is_printdb_available():
        pytest.skip("PrintDB repository not accessible in this sandbox")

    db = get_printdb()
    assert db is not None

    # 1. Every Material, Profile (excluding bare-rail sentinel), and Filament maps to a tracked community PrintDB record
    for key in MATERIAL_CATALOG:
        assert key in MATERIAL_PRINTDB_MAP, f"MATERIAL_CATALOG[{key!r}] is missing from MATERIAL_PRINTDB_MAP"
        rec = db.get(MATERIAL_PRINTDB_MAP[key])
        assert rec.origin == "community", f"PrintDB record {rec.id!r} is still in local/ — promote it to data/"

    for key in PROFILE_CATALOG:
        if key == "unsupported_rail":
            continue
        assert key in PROFILE_PRINTDB_MAP, f"PROFILE_CATALOG[{key!r}] is missing from PROFILE_PRINTDB_MAP"
        rec = db.get(PROFILE_PRINTDB_MAP[key])
        assert rec.origin == "community", f"PrintDB record {rec.id!r} is still in local/ — promote it to data/"

    for key in FILAMENT_CATALOG:
        assert key in FILAMENT_PRINTDB_MAP, f"FILAMENT_CATALOG[{key!r}] is missing from FILAMENT_PRINTDB_MAP"
        rec = db.get(FILAMENT_PRINTDB_MAP[key])
        assert rec.origin == "community", f"PrintDB record {rec.id!r} is still in local/ — promote it to data/"

    # 2. Every stepper, belt, hotend, z-drive, and bed mount resolves to a tracked community PrintDB record
    for cat_name, cat in (
        ("STEPPER_CATALOG", STEPPER_CATALOG),
        ("BELT_CATALOG", BELT_CATALOG),
        ("HOTEND_CATALOG", HOTEND_CATALOG),
        ("Z_DRIVE_MECHANISM_CATALOG", Z_DRIVE_MECHANISM_CATALOG),
        ("BED_MOUNT_CATALOG", BED_MOUNT_CATALOG),
    ):
        for key, entry in cat.items():
            rid = entry.get("printdb_id")
            assert rid, f"{cat_name}[{key!r}] missing printdb_id"
            rec = db.get(rid)
            assert rec.origin == "community", f"PrintDB record {rid!r} is still in local/ — promote it to data/"

    # Optional hardware catalogs contain sentinels such as "none". Verify
    # every populated ID too, regardless of unrelated private work in local/.
    _check_published_catalog_ids(db, vars(printer))


def _check_published_catalog_ids(db, catalogs):
    for name, entries in catalogs.items():
        if not name.endswith("_CATALOG") or not isinstance(entries, dict):
            continue
        for key, entry in entries.items():
            if isinstance(entry, dict) and (rid := entry.get("printdb_id")):
                assert db.get(rid).origin == "community", f"{name}[{key!r}] uses a private record"


def test_private_records_are_allowed_only_outside_catalog_dependencies():
    from types import SimpleNamespace

    records = {id_: SimpleNamespace(origin=id_) for id_ in ("community", "local")}
    db = SimpleNamespace(get=records.__getitem__)
    catalog = {"TEST_CATALOG": {"none": {}, "part": {"printdb_id": "community"}}}
    _check_published_catalog_ids(db, catalog)
    catalog["TEST_CATALOG"]["part"]["printdb_id"] = "local"
    with pytest.raises(AssertionError, match="uses a private record"):
        _check_published_catalog_ids(db, catalog)


def test_builtin_fallbacks_match_printdb_hydrated_values() -> None:
    """Built-in fallback catalogs (CI, Pyodide, minimal installs) must match PrintDB-hydrated values."""
    if not is_printdb_available():
        pytest.skip("PrintDB repository not accessible in this sandbox")

    import json
    import subprocess
    import sys

    probe = """
import json
from printsim.schema import printer, profiles
from printsim.fea import components
out = {
    "steppers": {
        k: {f: v.get(f) for f in ("motor_mass_g", "rotor_inertia_kg_m2", "holding_torque_nm", "phase_resistance_ohm", "inductance_mh")}
        for k, v in printer.STEPPER_CATALOG.items()
    },
    "profiles": {
        k: {f: getattr(v, f) for f in ("area_m2", "iy_m4", "iz_m4", "j_m4")}
        for k, v in profiles.PROFILE_CATALOG.items()
    },
    "carriages": {k: list(v) for k, v in components._RAIL_CARRIAGE_CATALOG.items()},
}
print(json.dumps(out))
"""
    no_db = json.loads(
        subprocess.check_output([sys.executable, "-c", "import sys; sys.modules['printdb'] = None\n" + probe])
    )
    diffs: list[str] = []
    for k, entry in STEPPER_CATALOG.items():
        fb = no_db["steppers"][k]
        for field in ("motor_mass_g", "rotor_inertia_kg_m2", "holding_torque_nm", "phase_resistance_ohm", "inductance_mh"):
            a, b = float(entry[field]), float(fb[field])
            if abs(a - b) > 1e-4 * max(abs(a), abs(b), 1e-30):
                diffs.append(f"STEPPER_CATALOG[{k!r}][{field!r}]: printdb={a} fallback={b}")
    for k, prof in PROFILE_CATALOG.items():
        fb = no_db["profiles"][k]
        for field in ("area_m2", "iy_m4", "iz_m4", "j_m4"):
            a, b = float(getattr(prof, field)), float(fb[field])
            if abs(a - b) > 1e-4 * max(abs(a), abs(b), 1e-30):
                diffs.append(f"PROFILE_CATALOG[{k!r}].{field}: printdb={a} fallback={b}")
    for k, tup in _RAIL_CARRIAGE_CATALOG.items():
        fb = no_db["carriages"][k]
        for idx, (a, b) in enumerate(zip(tup, fb)):
            if abs(float(a) - float(b)) > 1e-4 * max(abs(float(a)), abs(float(b)), 1e-30):
                diffs.append(f"_RAIL_CARRIAGE_CATALOG[{k!r}][{idx}]: printdb={a} fallback={b}")
    assert diffs == [], "Built-in fallbacks drifted from PrintDB:\n" + "\n".join(diffs)

"""Regression tests for the curated real-machine input-shaper benchmark suite."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from printsim.cli import app
from printsim.kb.shaper_benchmarks import (
    build_benchmark_spec,
    compare_benchmark_reports,
    load_shaper_benchmarks,
    run_shaper_benchmarks,
)


def test_shaper_benchmark_manifest_valid_and_complete() -> None:
    """Every machine entry builds a valid PrinterSpec and every sweep references valid IDs."""
    manifest = load_shaper_benchmarks()
    machines = manifest["machines"]
    assert len(machines) >= 20

    ids = set()
    for entry in machines:
        mid = entry["id"]
        assert mid not in ids, f"Duplicate benchmark id: {mid}"
        ids.add(mid)
        assert entry["tier"] in (1, 2)
        spec = build_benchmark_spec(entry)
        assert spec.name

    for sw in manifest.get("controlled_sweeps", []):
        assert sw["baseline_machine"] in ids
        assert sw["variant_machine"] in ids
        assert sw["axis"].upper() in ("X", "Y")
        assert sw["measured_ratio"] > 0.0


def test_switched_toolhead_preset_is_applied_before_entry_overrides() -> None:
    """A benchmark that names another toolhead gets that toolhead, not the base example's.

    The base examples spell out their own toolhead's stiffness, construction and offsets, so a plain
    merge solved every Xol and A4T machine with StealthBurner internals (350 N/mm clamshell).
    """
    from printsim.schema.printer import TOOLHEAD_PRESETS

    xol = TOOLHEAD_PRESETS["xol_compact"]
    entry = {
        "id": "t_switch",
        "base_preset": "corexy_voron_style.yaml",
        "overrides": {"toolhead": {"preset_id": "xol_compact", "total_mass_g": 350.0}},
    }
    th = build_benchmark_spec(entry).toolhead
    assert th.preset_id == "xol_compact"
    assert th.internal_stiffness_n_per_mm == xol["internal_stiffness_n_per_mm"] != 350.0
    assert str(getattr(th.body_construction, "value", th.body_construction)) == xol["body_construction"]
    assert list(th.cog_offset_mm) == xol["cog_offset_mm"]
    assert list(th.nozzle_offset_mm) == xol["nozzle_offset_mm"]
    assert th.total_mass_g == 350.0  # the entry's own value still wins over the preset's

    # Same preset as the base example: nothing is reloaded, the example's own values stay.
    same = {
        "id": "t_same",
        "base_preset": "corexy_voron_style.yaml",
        "overrides": {"toolhead": {"preset_id": "stealthburner", "total_mass_g": 410.0}},
    }
    base_th = build_benchmark_spec({"id": "t_base", "base_preset": "corexy_voron_style.yaml"}).toolhead
    same_th = build_benchmark_spec(same).toolhead
    assert same_th.internal_stiffness_n_per_mm == base_th.internal_stiffness_n_per_mm
    assert list(same_th.cog_offset_mm) == list(base_th.cog_offset_mm)

    # A preset id that does not exist is an error, not a silent StealthBurner.
    bad = {
        "id": "t_bad",
        "base_preset": "corexy_voron_style.yaml",
        "overrides": {"toolhead": {"preset_id": "xol2"}},
    }
    with pytest.raises(ValueError, match="not in TOOLHEAD_PRESETS"):
        build_benchmark_spec(bad)


def test_switched_gantry_kit_syncs_belt_routing_and_double_shear() -> None:
    """Switching gantry.hardware_kit from stock to a Monolith kit inherits monolith_short and double-shear pulleys."""
    entry = {
        "id": "t_mono_kit",
        "base_preset": "voron_trident_300.yaml",
        "overrides": {"gantry": {"hardware_kit": "monolith_ldo_cnc_2wd"}},
    }
    g = build_benchmark_spec(entry).gantry
    assert g.hardware_kit == "monolith_ldo_cnc_2wd"
    assert g.belt_routing == "monolith_short"
    assert g.double_shear_pulleys is True

    # Explicit entry override still wins over kit default
    entry_ov = {
        "id": "t_mono_kit_ov",
        "base_preset": "voron_trident_300.yaml",
        "overrides": {"gantry": {"hardware_kit": "monolith_ldo_cnc_2wd", "double_shear_pulleys": False}},
    }
    g_ov = build_benchmark_spec(entry_ov).gantry
    assert g_ov.belt_routing == "monolith_short"
    assert g_ov.double_shear_pulleys is False


def test_shaper_benchmarks_accuracy_and_controlled_sweeps() -> None:
    """Full curated real-machine benchmark suite meets accuracy & physical-trend guardrails."""
    rep = run_shaper_benchmarks()
    s_all = rep["summary"]["all"]
    s_t1 = rep["summary"]["tier1"]

    assert s_all["machines_evaluated"] >= 20
    assert s_t1["machines_evaluated"] >= 15
    assert s_all["overall_mape_pct"] is not None
    assert s_t1["overall_mape_pct"] is not None

    # Guardrail against major physics regressions (tighten as models improve)
    assert s_all["overall_mape_pct"] < 15.0
    assert s_t1["overall_mape_pct"] < 12.0

    # CoreXY-only architecture filter
    corexy_rep = run_shaper_benchmarks(architectures=["corexy"])
    assert corexy_rep["summary"]["all"]["machines_evaluated"] >= 20
    assert all(m["architecture"] == "corexy" for m in corexy_rep["machines"])
    assert corexy_rep["summary"]["all"]["overall_mape_pct"] < 12.0

    # Controlled same-machine A/B sweeps must preserve strong directional and ratio accuracy
    sweeps = rep["controlled_sweeps"]
    assert len(sweeps) >= 10
    dir_matches = sum(1 for sw in sweeps if sw["direction_match"])
    assert dir_matches >= len(sweeps) - 1, (
        f"Too many controlled sweeps flipped direction: {dir_matches}/{len(sweeps)}"
    )
    assert rep["summary"]["sweeps_ratio_mape_pct"] < 8.0

    # Damping is reported for every row that records it, read the way that row was measured; it is
    # shown, not gated, so only its presence is checked here.
    damping = rep["summary"]["damping"]
    assert damping["machines_evaluated"] >= 9 and damping["mape_pct"] is not None
    # Joint and belt-cord loss factors were calibrated to 21 axes (2026-11-30: bias -2.5 %, MAPE 26.6 %;
    # 29 axes: -4.0 %, 30.5 %). On the expanded 90-axis set including Komikaze's 22-stage Testbed Trident
    # (2026-12-06), adding taut-belt Kelvin-Voigt viscoelastic rate loss (Cepon et al. 2011; EPDM DMA),
    # amplitude-independent lubricated guideway & idler-bearing viscous grease drag (Imai & Noguchi 2021;
    # SKF miniature bearing model), exact Den Hartog -3 dB Coulomb PSD width, and water-cooled/cable-chain
    # conduits reduced damping MAPE from 23.69 % to 22.26 % (bias -16.0 % -> -7.6 %) and lifted own-rule
    # shaper type agreement from 91/160 to 98/160.
    assert abs(damping["mean_signed_error_pct"]) < 10.0, damping
    assert damping["mape_pct"] < 30.0, damping
    for r in rep["machines"]:
        for ax in ("x", "y"):
            if r.get(f"measured_{ax}_damping_ratio") is not None:
                assert r[f"{ax}_damping_estimator"] in ("shaketune", "half_power")
                assert r[f"predicted_{ax}_damping_ratio"] is not None, (r["id"], ax)

    _check_type_agreement_all_rows(rep)
    # Shaper type under the rule that made the pick, on rows run on Klipper before c339bb0c: 26 of 34
    # since the graphs carry the unresolved upper mode (2026-11-30); 17 of 34 on bare single peaks.
    # On the 44-axis set including Greg's 8 high-ApH Shake&Tune axes (2026-12-05), Shake&Tune's
    # estimated damping (~0.03 predicted vs ~0.05 measured on high-ApH/HULA builds) tips close MZV/EI
    # ties to EI (matching Greg's ζ=0.031 E6 Y run), yielding 29/44 (65.9%; non-Greg stays 27/36 = 75%).
    pre = rep["summary"]["type_agreement_all_rows"]["by_pick_rule"]["klipper_pre_2025_10"]
    assert pre["matching"] >= 0.64 * pre["axes"]


def _check_type_agreement_all_rows(rep: dict) -> None:
    """The all-rows type summary recounts from the per-row picks, under each rule and each row's own."""
    from printsim.fea.klipper_shaper import SHAPER_FIRMWARE_RULES

    st = rep["summary"]["type_agreement_all_rows"]
    named = [
        (r, ax)
        for r in rep["machines"]
        for ax in ("x", "y")
        if r[f"{ax}_type_label"] and r[f"predicted_{ax}_recommended_by_firmware"]
    ]
    assert st["axes"] == st["own_rule"]["axes"] == len(named) > 0
    assert st["recommended_axes"] == sum(r[f"{ax}_recommended"] is not None for r, ax in named)
    own = [r[f"predicted_{ax}_recommended_by_firmware"][r["shaper_firmware"]] == r[f"{ax}_type_label"] for r, ax in named]
    assert st["own_rule"]["matching"] == sum(own)
    assert sum(g["axes"] for g in st["by_pick_rule"].values()) == st["axes"]
    assert sum(g["matching"] for g in st["by_pick_rule"].values()) == sum(own)
    for rule in SHAPER_FIRMWARE_RULES:
        assert st["by_firmware"][rule]["matching"] == sum(
            r[f"predicted_{ax}_recommended_by_firmware"][rule] == r[f"{ax}_type_label"] for r, ax in named
        )
    for r, ax in named:  # the evaluated graph's own pick is the entry for the row's own rule
        assert r[f"predicted_{ax}_recommended_by_firmware"][r["shaper_firmware"]] == r[f"predicted_{ax}_recommended"]
    # Kalico never auto-picks plain ZV.
    assert not any(r[f"predicted_{ax}_recommended_by_firmware"]["kalico"] == "ZV" for r, ax in named)


def test_compare_benchmark_reports_tracks_improvements_and_regressions() -> None:
    """Baseline diff engine detects improved, regressed, and unchanged axes accurately."""
    baseline = {
        "generated_at": "2026-11-27T00:00:00+00:00",
        "summary": {
            "all": {"overall_mape_pct": 12.0},
            "tier1": {"overall_mape_pct": 11.0},
        },
        "machines": [
            {
                "id": "m1",
                "name": "Machine 1",
                "tier": 1,
                "predicted_x_hz": 55.0,
                "x_error_pct": -10.0,
                "predicted_y_hz": 44.0,
                "y_error_pct": +10.0,
            },
        ],
    }
    current = {
        "generated_at": "2026-11-27T01:00:00+00:00",
        "summary": {
            "all": {"overall_mape_pct": 9.5},
            "tier1": {"overall_mape_pct": 8.5},
        },
        "machines": [
            {
                "id": "m1",
                "name": "Machine 1",
                "tier": 1,
                "predicted_x_hz": 58.0,
                "x_error_pct": -5.0,  # improved by 5%
                "predicted_y_hz": 46.0,
                "y_error_pct": +15.0,  # regressed by 5%
            },
        ],
    }
    diff = compare_benchmark_reports(baseline, current)
    assert diff["overall_mape_delta_pct"] == -2.5
    assert diff["tier1_mape_delta_pct"] == -2.5
    assert diff["improved_axes"] == 1
    assert diff["regressed_axes"] == 1
    assert diff["unchanged_axes"] == 0
    assert diff["machines"][0]["x_status"] == "improved"
    assert diff["machines"][0]["y_status"] == "regressed"


def test_cli_shaper_benchmark_smoke_and_compare(tmp_path) -> None:
    """CLI `printsim shaper-benchmark` supports filtering, --save, --compare, and --json."""
    runner = CliRunner()
    snap = tmp_path / "baseline.json"

    res1 = runner.invoke(
        app,
        [
            "shaper-benchmark",
            "--machine",
            "voron_trident_300_jeffk_hot",
            "--no-sweeps",
            "--save",
            str(snap),
            "--json",
        ],
    )
    assert res1.exit_code == 0, res1.output
    data1 = json.loads(res1.output)
    assert data1["summary"]["all"]["machines_evaluated"] == 1
    assert snap.exists()

    res2 = runner.invoke(
        app,
        [
            "shaper-benchmark",
            "--machine",
            "voron_trident_300_jeffk_hot",
            "--no-sweeps",
            "--compare",
            str(snap),
            "--json",
        ],
    )
    assert res2.exit_code == 0, res2.output
    data2 = json.loads(res2.output)
    assert data2["diff"]["overall_mape_delta_pct"] == 0.0
    assert data2["diff"]["regressed_axes"] == 0


# --------------------------------------------------------------------------------------------
# Gold-standard machines, evidence kinds and full shaper fits
# --------------------------------------------------------------------------------------------

KLIPPER_CONSOLE = """\
Calculating the best input shaper parameters for x axis
Fitted shaper 'zv' frequency = 59.0 Hz (vibrations = 4.6%, smoothing ~= 0.050)
To avoid too much smoothing with 'zv', suggested max_accel <= 14000 mm/sec^2
Fitted shaper 'mzv' frequency = 53.0 Hz (vibrations = 0.9%, smoothing ~= 0.070)
To avoid too much smoothing with 'mzv', suggested max_accel <= 9600 mm/sec^2
Fitted shaper 'ei' frequency = 64.2 Hz (vibrations = 0.5%, smoothing ~= 0.081)
To avoid too much smoothing with 'ei', suggested max_accel <= 8300 mm/sec^2
Fitted shaper '2hump_ei' frequency = 77.8 Hz (vibrations = 0.0%, smoothing ~= 0.091)
To avoid too much smoothing with '2hump_ei', suggested max_accel <= 7400 mm/sec^2
Fitted shaper '3hump_ei' frequency = 92.4 Hz (vibrations = 0.0%, smoothing ~= 0.099)
To avoid too much smoothing with '3hump_ei', suggested max_accel <= 6700 mm/sec^2
Recommended shaper_type_x = mzv, shaper_freq_x = 53.0 Hz
Calculating the best input shaper parameters for y axis
Fitted shaper 'zv' frequency = 41.0 Hz (vibrations = 9.1%, smoothing ~= 0.103)
To avoid too much smoothing with 'zv', suggested max_accel <= 6800 mm/sec^2
Fitted shaper 'mzv' frequency = 38.2 Hz (vibrations = 2.4%, smoothing ~= 0.134)
To avoid too much smoothing with 'mzv', suggested max_accel <= 5000 mm/sec^2
Fitted shaper 'ei' frequency = 46.0 Hz (vibrations = 1.6%, smoothing ~= 0.158)
To avoid too much smoothing with 'ei', suggested max_accel <= 4300 mm/sec^2
Fitted shaper '2hump_ei' frequency = 55.6 Hz (vibrations = 0.3%, smoothing ~= 0.178)
To avoid too much smoothing with '2hump_ei', suggested max_accel <= 3800 mm/sec^2
Fitted shaper '3hump_ei' frequency = 66.0 Hz (vibrations = 0.1%, smoothing ~= 0.193)
To avoid too much smoothing with '3hump_ei', suggested max_accel <= 3500 mm/sec^2
Recommended shaper_type_y = ei, shaper_freq_y = 46.0 Hz
"""

KALICO_CONSOLE = """\
Calculating the best input shaper parameters for y axis
Fitted shaper 'mzv' frequency = 84.6 Hz (vibration score = 2.10%, smoothing ~= 0.022, combined score = 1.234e-02)
To avoid too much smoothing with 'mzv', suggested max_accel <= 21100 mm/sec^2
Fitted shaper 'ei' frequency = 101.0 Hz (vibration score = 0.80%, smoothing ~= 0.024, combined score = 9.1e-03)
To avoid too much smoothing with 'ei', suggested max_accel <= 19000 mm/sec^2
Fitted shaper '2hump_ei' frequency = 121.4 Hz (vibration score = 0.10%, smoothing ~= 0.027, combined score = 8.0e-03)
To avoid too much smoothing with '2hump_ei', suggested max_accel <= 16700 mm/sec^2
Recommended shaper_type_y = mzv, shaper_freq_y = 84.6 Hz
"""

# Kalico main's own find_best_shaper on PrintSim's clean 60 Hz PSD, with its default list, printed
# the way Kalico's console prints it: the six smoothers first, then mzv / ei / 2hump_ei.
KALICO_DEFAULT_CONSOLE = """\
Calculating the best input shaper parameters for x axis
Fitted smoother 'smooth_zv' frequency = 60.4 Hz (vibration score = 0.78%, smoothing ~= 0.047, combined score = 1.898e-04)
To avoid too much smoothing with 'smooth_zv', suggested max_accel <= 13100 mm/sec^2
Fitted smoother 'smooth_mzv' frequency = 59.6 Hz (vibration score = 0.00%, smoothing ~= 0.059, combined score = 6.648e-05)
To avoid too much smoothing with 'smooth_mzv', suggested max_accel <= 10100 mm/sec^2
Fitted smoother 'smooth_ei' frequency = 61.2 Hz (vibration score = 0.00%, smoothing ~= 0.064, combined score = 7.206e-05)
To avoid too much smoothing with 'smooth_ei', suggested max_accel <= 9400 mm/sec^2
Fitted smoother 'smooth_2hump_ei' frequency = 61.3 Hz (vibration score = 0.00%, smoothing ~= 0.066, combined score = 7.505e-05)
To avoid too much smoothing with 'smooth_2hump_ei', suggested max_accel <= 9100 mm/sec^2
Fitted smoother 'smooth_zvd_ei' frequency = 69.0 Hz (vibration score = 0.00%, smoothing ~= 0.077, combined score = 8.943e-05)
To avoid too much smoothing with 'smooth_zvd_ei', suggested max_accel <= 7800 mm/sec^2
Fitted smoother 'smooth_si' frequency = 61.1 Hz (vibration score = 0.00%, smoothing ~= 0.067, combined score = 7.631e-05)
To avoid too much smoothing with 'smooth_si', suggested max_accel <= 8900 mm/sec^2
Fitted shaper 'mzv' frequency = 59.4 Hz (vibration score = 0.08%, smoothing ~= 0.058, combined score = 7.644e-05)
To avoid too much smoothing with 'mzv', suggested max_accel <= 10400 mm/sec^2
Fitted shaper 'ei' frequency = 72.6 Hz (vibration score = 0.00%, smoothing ~= 0.063, combined score = 7.061e-05)
To avoid too much smoothing with 'ei', suggested max_accel <= 9600 mm/sec^2
Fitted shaper '2hump_ei' frequency = 92.8 Hz (vibration score = 0.00%, smoothing ~= 0.066, combined score = 7.476e-05)
To avoid too much smoothing with '2hump_ei', suggested max_accel <= 9100 mm/sec^2
Recommended shaper_type_x = smooth_mzv, shaper_freq_x = 59.6 Hz
"""

GRAPH_LEGEND = """\
ZV (114.4 Hz, vibr=0.9%, sm~=0.01, accel<=51000)
MZV (117.4 Hz, vibr=0.0%, sm~=0.02, accel<=40600)
EI (140.4 Hz, vibr=0.0%, sm~=0.02, accel<=36700)
2HUMP_EI (167.0 Hz, vibr=0.0%, sm~=0.02, accel<=33000)
3HUMP_EI (190.2 Hz, vibr=0.0%, sm~=0.03, accel<=29000)
Recommended shaper: MZV
"""


def _gold_entry(**changes):
    """A synthetic row that meets every gold requirement."""
    fits = {
        name: {"freq_hz": f}
        for name, f in (("ZV", 59.0), ("MZV", 53.0), ("EI", 64.2), ("2HUMP_EI", 77.8), ("3HUMP_EI", 92.4))
    }
    entry = {
        "id": "t_gold",
        "name": "Synthetic gold row",
        "tier": 1,
        "gold": True,
        "evidence": "klipper_console",
        "architecture": "corexy",
        "base_preset": "corexy_voron_style.yaml",
        "firmware": {"name": "klipper", "run_date": "2025-07-10"},
        "hardware_evidence": {
            "toolhead_mass": "weighed 455 g",
            "belt_tension": "110 Hz pluck on 150 mm",
            "xy_motors": "LDO 2504AH @ 1.4 A",
            "drive_mode": "2WD",
            "accelerometer": "ADXL345 on the toolhead board",
        },
        "overrides": {
            "toolhead": {"total_mass_g": 455.0},
            "gantry": {"drive_mode": "2wd", "belt": {"pretension_n": 9.0}},
            "kinematics": {"xy_stepper": {"run_current_a": 1.4}},
        },
        "measured": {
            "x_freq_hz": 53.0,
            "x_shaper": "MZV",
            "x_recommended": "MZV",
            "x_fits": fits,
            "y_freq_hz": None,
            "y_shaper": None,
        },
    }
    entry.update(changes)
    return entry


def _write_manifest(path, machines):
    import yaml

    path.write_text(yaml.safe_dump({"version": 1, "machines": machines}), encoding="utf-8")
    return path


def test_every_row_records_evidence_and_consistent_fits() -> None:
    """Every row says where its numbers came from, and its fits agree with its headline number."""
    from printsim.kb.shaper_benchmarks import (
        EVIDENCE_KINDS,
        gold_readiness,
        measured_consistency_errors,
    )

    for entry in load_shaper_benchmarks()["machines"]:
        assert entry.get("evidence") in EVIDENCE_KINDS, f"{entry['id']}: evidence {entry.get('evidence')!r}"
        assert not measured_consistency_errors(entry), (entry["id"], measured_consistency_errors(entry))
        if entry.get("gold") is True:
            assert not gold_readiness(entry), (entry["id"], gold_readiness(entry))
        if entry.get("tier") == 2:
            assert entry["evidence"] == "community_consensus", entry["id"]


def test_gold_readiness_names_each_missing_item() -> None:
    from printsim.kb.shaper_benchmarks import gold_readiness

    assert gold_readiness(_gold_entry()) == []

    cfg = _gold_entry(evidence="printer_cfg")
    assert any("evidence is 'printer_cfg'" in m for m in gold_readiness(cfg))

    no_fw = _gold_entry(firmware={})
    assert {"firmware.name", "firmware.run_date"} <= set(gold_readiness(no_fw))

    partial = _gold_entry()
    partial["measured"] = {**partial["measured"], "x_fits": {"MZV": {"freq_hz": 53.0}}}
    assert "x_fits for ZV, EI, 2HUMP_EI, 3HUMP_EI" in gold_readiness(partial)

    # Kalico since its 2026-11-02 rework does not fit plain ZV or 3HUMP_EI, so a Kalico row needs its
    # own nine: the six smoothers it tries first, then MZV, EI and 2HUMP_EI.
    kalico = _gold_entry(firmware={"name": "kalico", "run_date": "2026-11-20"})
    classic = {k: {"freq_hz": v} for k, v in (("MZV", 53.0), ("EI", 64.2), ("2HUMP_EI", 77.8))}
    kalico["measured"] = {**kalico["measured"], "x_fits": classic}
    assert (
        "x_fits for SMOOTH_ZV, SMOOTH_MZV, SMOOTH_EI, SMOOTH_2HUMP_EI, SMOOTH_ZVD_EI, SMOOTH_SI"
        in gold_readiness(kalico)
    )
    smoothers = {
        f"SMOOTH_{k}": {"freq_hz": 53.0} for k in ("ZV", "MZV", "EI", "2HUMP_EI", "ZVD_EI", "SI")
    }
    kalico["measured"] = {**kalico["measured"], "x_fits": {**smoothers, **classic}}
    assert gold_readiness(kalico) == []

    inherited = _gold_entry(overrides={"toolhead": {"total_mass_g": 455.0}})
    assert any(
        m.startswith("overrides to state gantry.belt.pretension_n") for m in gold_readiness(inherited)
    )


def test_shaper_pick_rule_follows_firmware_and_run_date() -> None:
    from printsim.kb.shaper_benchmarks import shaper_pick_rule

    klipper_old = {"firmware": {"name": "klipper", "run_date": "2025-07-10"}}
    klipper_late = {"firmware": {"name": "klipper", "run_date": "2026-02-01"}}
    klipper_new = {"firmware": {"name": "klipper", "run_date": "2026-02-01", "pick_rule": "post_2025_10"}}
    assert shaper_pick_rule(klipper_old) == "klipper_pre_2025_10"
    assert shaper_pick_rule(klipper_late) == "klipper_unknown"
    assert shaper_pick_rule(klipper_new) == "klipper_post_2025_10"
    assert shaper_pick_rule({"firmware": {"name": "kalico"}}) == "kalico"
    assert shaper_pick_rule({"firmware": {"name": "kalico", "run_date": "2025-05-10"}}) == "kalico_pre_2026_11"
    assert (
        shaper_pick_rule({"firmware": {"name": "kalico", "run_date": "2025-05-10", "pick_rule": "kalico"}})
        == "kalico"
    )
    assert shaper_pick_rule({}) == "unknown"
    # Shake&Tune prints the installed firmware's own pick, so its rows follow their firmware.
    from printsim.kb.shaper_benchmarks import measurement_tool

    st_kalico = {"evidence": "shaketune_graph", "firmware": {"name": "kalico"}}
    st_old = {"evidence": "discord_report", "firmware": {"name": "klipper", "run_date": "2024-07-14", "tool": "shaketune"}}
    assert shaper_pick_rule(st_kalico) == "kalico" and measurement_tool(st_kalico) == "shaketune"
    assert shaper_pick_rule(st_old) == "klipper_pre_2025_10" and measurement_tool(st_old) == "shaketune"
    assert measurement_tool(klipper_old) == "firmware"


def test_shaper_ei_defs_follow_firmware_run_date_and_row() -> None:
    """A run fits EI / 2HUMP_EI / 3HUMP_EI as its firmware's master defined them on its run date,
    unless it is on an old pick rule past its change date (an older build) or the row says."""
    from printsim.kb.shaper_benchmarks import shaper_ei_defs

    def kl(run, **kw):
        return {"firmware": {"name": "klipper", "run_date": run, **kw}}

    assert shaper_ei_defs(kl("2025-09-21")) == "closed_form"
    assert shaper_ei_defs(kl("2025-09-22")) == "polynomial_missing_comma"  # 5da026a337, still the legacy rule
    assert shaper_ei_defs(kl("2026-03-30", pick_rule="post_2025_10")) == "polynomial_missing_comma"
    assert shaper_ei_defs(kl("2026-03-31", pick_rule="post_2025_10")) == "polynomial"  # 0d1445a723
    # on the legacy rule after master left it: an older build (a tagged release), so the rule's own
    assert shaper_ei_defs(kl("2026-09-11", pick_rule="pre_2025_10")) == "auto"
    # an unnamed firmware is taken as Klipper
    assert shaper_ei_defs({"firmware": {"run_date": "2026-05-25"}}) == "polynomial"
    # Kalico got the same definitions on 2026-11-02 and the comma on 2026-11-18
    assert shaper_ei_defs({"firmware": {"name": "kalico", "run_date": "2026-10-11"}}) == "closed_form"
    assert shaper_ei_defs({"firmware": {"name": "kalico", "run_date": "2026-11-10"}}) == "polynomial_missing_comma"
    assert shaper_ei_defs({"firmware": {"name": "kalico", "run_date": "2026-11-20"}}) == "polynomial"
    assert shaper_ei_defs({"firmware": {"name": "kalico", "run_date": "2026-11-20", "pick_rule": "pre_2026_11"}}) == "auto"
    assert shaper_ei_defs({"firmware": {"name": "kalico"}}) == "auto" and shaper_ei_defs({}) == "auto"
    # the row's own evidence wins
    assert shaper_ei_defs({"firmware": {"run_date": "2026-08-05", "shaper_ei_defs": "closed_form"}}) == "closed_form"
    with pytest.raises(ValueError, match="shaper_ei_defs"):
        shaper_ei_defs({"id": "x", "firmware": {"shaper_ei_defs": "closed"}})
    # Rows whose fits show the definition say so (see the manifest header for the ratios)
    rows = {e["id"]: e for e in load_shaper_benchmarks()["machines"]}
    for rid, want in (
        ("monolith_zero_m0_2wd_zruncho", "closed_form"),
        ("monolith_zero_m0_awd_zruncho", "closed_form"),
        ("cw_belt_shootout_epdm_fg", "closed_form"),
        ("voron_24_300_a4t_yamisam", "polynomial"),
    ):
        assert shaper_ei_defs(rows[rid]) == want, rid


def test_shaketune_legend_gives_the_firmware_pick_by_version() -> None:
    """Shake&Tune's "performance" line is the firmware's pick up to v3 and its own pick from v4."""
    from printsim.kb.klipper_output import parse_klipper_shaper_output, shaketune_firmware_pick

    two_lines = "Recommended performance shaper: MZV @ 49.6 Hz\nRecommended low vibrations shaper: EI @ 59.8 Hz"
    assert shaketune_firmware_pick("v2.5.0\n" + two_lines) == ("MZV", 49.6)
    assert shaketune_firmware_pick("v4.1.0-1-g66f5e32\n" + two_lines) == ("EI", 59.8)
    assert shaketune_firmware_pick(two_lines) is None  # no version string: ambiguous
    assert shaketune_firmware_pick("Recommended performance shaper: MZV @ 65.8 Hz") == ("MZV", 65.8)
    assert shaketune_firmware_pick("Recommended best shaper: MZV @ 39.0 Hz") == ("MZV", 39.0)
    v5 = "Recommended filters:\n    -> For performance: ZV @ 70.0 Hz\n    -> For low vibrations: MZV @ 65.8 Hz"
    assert shaketune_firmware_pick(v5) == ("MZV", 65.8)
    assert shaketune_firmware_pick("    -> Best shaper: EI @ 56.4 Hz") == ("EI", 56.4)
    legend = (
        "ZV (66.8 Hz, vibr=7.5%, sm~=0.04, accel<=17200)\n"
        "MZV (65.8 Hz, vibr=2.7%, sm~=0.05, accel<=12600)\n"
        "Recommended performance shaper: MZV @ 65.8 Hz\n"
    )
    parsed = parse_klipper_shaper_output(legend, axis="x")["x"]
    assert (parsed["recommended"], parsed["recommended_freq_hz"]) == ("MZV", 65.8)
    assert set(parsed["fits"]) == {"ZV", "MZV"}


def test_shaketune_rows_run_under_their_firmware_rule() -> None:
    """richardjm's 2024 Shake&Tune run is scored under Klipper's pre-c339bb0c rule, like for like."""
    from printsim.fea.klipper_shaper import SHAPER_FIRMWARE_RULES

    rep = run_shaper_benchmarks(machine_ids=["voron_24_250_tap_richardjm"], include_sweeps=False)
    row = rep["machines"][0]
    assert row["measurement_tool"] == "shaketune"
    assert row["shaper_pick_rule"] == "klipper_pre_2025_10" and row["shaper_firmware"] == "klipper_legacy"
    for ax in ("x", "y"):
        picks = row[f"predicted_{ax}_recommended_by_firmware"]
        assert set(picks) == set(SHAPER_FIRMWARE_RULES)
        assert picks["klipper_legacy"] == row[f"predicted_{ax}_recommended"]  # the graph's own pick
    assert set(rep["summary"]["type_agreement"]) == {"klipper_pre_2025_10"}


def test_kalico_before_its_smoother_rework_runs_as_legacy_klipper() -> None:
    """Kalico's shaper_calibrate.py was Klipper's pre-c339bb0c code until 2026-11-02 (fb200af0:
    Klipper's five shapers, score and 1.2 / 1.05 / 1.1 thresholds), so an earlier run is evaluated
    as legacy Klipper and must record Klipper's five fits to be gold."""
    from printsim.kb.shaper_benchmarks import PICK_RULE_SHAPER_FIRMWARE, gold_readiness, shaper_pick_rule

    early = {"firmware": {"name": "kalico", "run_date": "2026-11-01", "tool": "shaketune"}}
    late = {"firmware": {"name": "kalico", "run_date": "2026-11-02"}}
    stale = {"firmware": {"name": "kalico", "run_date": "2026-11-20", "pick_rule": "pre_2026_11"}}
    assert shaper_pick_rule(early) == "kalico_pre_2026_11"
    assert PICK_RULE_SHAPER_FIRMWARE["kalico_pre_2026_11"] == "klipper_legacy"
    assert shaper_pick_rule(late) == "kalico"
    assert shaper_pick_rule(stale) == "kalico_pre_2026_11"
    assert shaper_pick_rule({"firmware": {"name": "kalico"}}) == "kalico"  # undated: current Kalico

    def fits_missing(entry: dict) -> list[str]:
        row = {**entry, "measured": {"x_freq_hz": 50.0, "x_fits": {"MZV": {"freq_hz": 50.0}}}}
        return [m for m in gold_readiness(row) if m.startswith("x_fits for")]

    assert fits_missing(early) == ["x_fits for ZV, EI, 2HUMP_EI, 3HUMP_EI"]
    late_missing = fits_missing(late)[0].removeprefix("x_fits for ").split(", ")
    assert "SMOOTH_MZV" in late_missing and "ZV" not in late_missing and "3HUMP_EI" not in late_missing

    rows = {
        r["id"]: r
        for r in run_shaper_benchmarks(
            machine_ids=["tridentbert_trident300_awd_elfuego_air_20261101"], include_sweeps=False
        )["machines"]
    }
    row = rows["tridentbert_trident300_awd_elfuego_air_20261101"]
    assert row["shaper_pick_rule"] == "kalico_pre_2026_11" and row["shaper_firmware"] == "klipper_legacy"
    assert row["measurement_tool"] == "shaketune"


def test_fits_pinned_at_the_firmware_ceiling_are_not_scored() -> None:
    """Tridentbert R7 (Shake&Tune, 2026-10-08): 2HUMP_EI and 3HUMP_EI sit at the raised 200 Hz cap."""
    from types import SimpleNamespace

    from printsim.kb.shaper_benchmarks import _axis_detail, max_shaper_freq_hz

    measured = {
        "x_fits": {
            "ZV": {"freq_hz": 147.2},
            "MZV": {"freq_hz": 144.2},
            "EI": {"freq_hz": 167.0},
            "2HUMP_EI": {"freq_hz": 199.8},
            "3HUMP_EI": {"freq_hz": 199.8},
        }
    }
    graph = SimpleNamespace(
        candidates=[SimpleNamespace(name=n, freq_hz=150.0) for n in measured["x_fits"]],
        recommended_shaper="MZV",
        peak_freq_hz=140.0,
    )
    raised = {"firmware": {"name": "kalico", "max_shaper_freq_hz": 200.0}}
    detail = _axis_detail(measured, "x", graph, max_shaper_freq_hz(raised))
    assert set(detail["x_fit_errors_pct"]) == {"ZV", "MZV", "EI"}
    assert detail["x_capped_fits"] == ["2HUMP_EI", "3HUMP_EI"]

    # With the stock 150 Hz ceiling the same EI fit would be scored, and a fit at 149.8 would not.
    stock = _axis_detail({"x_fits": {"EI": {"freq_hz": 149.8}}}, "x", graph, max_shaper_freq_hz({}))
    assert stock["x_capped_fits"] == ["EI"] and stock["x_fit_errors_pct"] is None


def test_parse_klipper_console_kalico_console_and_graph_legend() -> None:
    from printsim.kb.klipper_output import fits_to_benchmark_yaml, parse_klipper_shaper_output
    from printsim.kb.shaper_benchmarks import measured_consistency_errors

    both = parse_klipper_shaper_output(KLIPPER_CONSOLE)
    assert set(both) == {"x", "y"}
    assert set(both["x"]["fits"]) == {"ZV", "MZV", "EI", "2HUMP_EI", "3HUMP_EI"}
    assert both["x"]["fits"]["ZV"] == {
        "freq_hz": 59.0,
        "vibrations_pct": 4.6,
        "smoothing": 0.05,
        "max_accel_mm_s2": 14000.0,
    }
    assert (both["x"]["recommended"], both["x"]["recommended_freq_hz"]) == ("MZV", 53.0)
    assert (both["y"]["recommended"], both["y"]["recommended_freq_hz"]) == ("EI", 46.0)

    measured = fits_to_benchmark_yaml(both)
    assert measured["x_freq_hz"] == 53.0 and measured["x_shaper"] == "MZV"
    assert measured["y_freq_hz"] == 46.0 and measured["y_recommended"] == "EI"
    assert not measured_consistency_errors({"measured": measured})

    # Mainsail shows the console newest-first; a pasted copy arrives upside down.
    flipped = parse_klipper_shaper_output("\n".join(reversed(KLIPPER_CONSOLE.splitlines())))
    assert flipped == both

    kalico = parse_klipper_shaper_output(KALICO_CONSOLE)
    assert set(kalico["y"]["fits"]) == {"MZV", "EI", "2HUMP_EI"}
    assert kalico["y"]["fits"]["EI"]["vibrations_pct"] == 0.8
    assert kalico["y"]["fits"]["2HUMP_EI"]["max_accel_mm_s2"] == 16700.0

    # Kalico prints its smoothers as "Fitted smoother": all nine fits and the smoother it picked
    default = parse_klipper_shaper_output(KALICO_DEFAULT_CONSOLE)["x"]
    assert set(default["fits"]) == {
        "SMOOTH_ZV", "SMOOTH_MZV", "SMOOTH_EI", "SMOOTH_2HUMP_EI", "SMOOTH_ZVD_EI", "SMOOTH_SI",
        "MZV", "EI", "2HUMP_EI",
    }
    assert (default["recommended"], default["recommended_freq_hz"]) == ("SMOOTH_MZV", 59.6)
    assert default["fits"]["SMOOTH_ZVD_EI"] == {
        "freq_hz": 69.0,
        "vibrations_pct": 0.0,
        "smoothing": 0.077,
        "max_accel_mm_s2": 7800.0,
    }

    legend = parse_klipper_shaper_output(GRAPH_LEGEND, axis="y")
    assert set(legend["y"]["fits"]) == {"ZV", "MZV", "EI", "2HUMP_EI", "3HUMP_EI"}
    assert legend["y"]["fits"]["EI"]["freq_hz"] == 140.4
    assert (legend["y"]["recommended"], legend["y"]["recommended_freq_hz"]) == ("MZV", 117.4)


def test_runner_scores_every_fit_and_rejects_incomplete_gold(tmp_path) -> None:
    rep = run_shaper_benchmarks(machine_ids=["cw_belt_shootout_epdm_fg"], include_sweeps=False)
    row = rep["machines"][0]
    assert row["evidence"] == "klipper_graph"
    assert set(row["y_fit_errors_pct"]) == {"ZV", "MZV", "EI"}
    assert rep["summary"]["fits"]["fits_evaluated"] == 3
    # The headline score still uses the one recorded shaper (ZV for this row).
    assert row["y_error_pct"] == row["y_fit_errors_pct"]["ZV"]

    rep_gold = run_shaper_benchmarks(manifest_path=_write_manifest(tmp_path / "g.yaml", [_gold_entry()]))
    s_gold = rep_gold["summary"]["gold"]
    assert s_gold["machines_evaluated"] == 1 and s_gold["fits_evaluated"] == 5
    assert rep_gold["machines"][0]["x_type_match"] is not None
    assert set(s_gold["type_agreement"]) == {"klipper_pre_2025_10"}

    bad = _gold_entry(firmware={})
    with pytest.raises(ValueError, match="says gold: true but is missing"):
        run_shaper_benchmarks(manifest_path=_write_manifest(tmp_path / "b.yaml", [bad]))


def test_cli_parse_shaper_output_and_gold_audit(tmp_path) -> None:
    import yaml

    runner = CliRunner()
    pasted = tmp_path / "console.txt"
    pasted.write_text(KLIPPER_CONSOLE, encoding="utf-8")
    res = runner.invoke(app, ["parse-shaper-output", str(pasted)])
    assert res.exit_code == 0, res.output
    measured = yaml.safe_load(res.output)["measured"]
    assert measured["x_recommended"] == "MZV"
    assert measured["y_fits"]["3HUMP_EI"]["freq_hz"] == 66.0

    res = runner.invoke(app, ["shaper-benchmark", "--gold-audit", "--json"])
    assert res.exit_code == 0, res.output
    audit = json.loads(res.output)
    assert len(audit) == len(load_shaper_benchmarks()["machines"])
    assert all(a["missing"] for a in audit if a["evidence"] == "printer_cfg")


def test_rows_are_evaluated_under_the_firmware_rule_that_made_their_pick(tmp_path) -> None:
    """A row whose pick rule is known runs under the matching ``kinematics.shaper_firmware``."""
    machines = [
        _gold_entry(id="t_pre", firmware={"name": "klipper", "run_date": "2025-07-10"}),
        _gold_entry(id="t_post", firmware={"name": "klipper", "run_date": "2026-03-01", "pick_rule": "post_2025_10"}),
        _gold_entry(id="t_kal", gold=False, firmware={"name": "kalico", "run_date": "2026-11-20"}),
        _gold_entry(id="t_kal_old", gold=False, firmware={"name": "kalico", "run_date": "2026-03-01"}),
        _gold_entry(id="t_unk", gold=False, firmware={}),
    ]
    rep = run_shaper_benchmarks(manifest_path=_write_manifest(tmp_path / "fw.yaml", machines), include_sweeps=False)
    used = {r["id"]: (r["shaper_pick_rule"], r["shaper_firmware"]) for r in rep["machines"]}
    assert used == {
        "t_pre": ("klipper_pre_2025_10", "klipper_legacy"),
        "t_post": ("klipper_post_2025_10", "klipper"),
        "t_kal": ("kalico", "kalico"),
        "t_kal_old": ("kalico_pre_2026_11", "klipper_legacy"),
        "t_unk": ("unknown", "klipper"),
    }


def test_kalico_smoother_fits_and_pick_are_scored_against_kalicos_own_names() -> None:
    """A measured smooth_mzv is compared with PrintSim's KALICO_SMOOTH_MZV fit when the graph was
    evaluated under ``kalico``, and with the MZV fit otherwise."""
    from types import SimpleNamespace

    from printsim.kb.shaper_benchmarks import _axis_detail, _match_shaper_freq_hz, max_shaper_freq_hz

    kalico_graph = SimpleNamespace(
        candidates=[
            SimpleNamespace(name="KALICO_SMOOTH_MZV", freq_hz=60.0),
            SimpleNamespace(name="MZV", freq_hz=58.0),
        ],
        recommended_shaper="KALICO_SMOOTH_MZV",
        peak_freq_hz=60.0,
    )
    shaper = SimpleNamespace(effective_freq_hz=55.0)
    assert _match_shaper_freq_hz(shaper, kalico_graph, "smooth_mzv") == (60.0, "SMOOTH_MZV")
    klipper_graph = SimpleNamespace(candidates=[SimpleNamespace(name="MZV", freq_hz=58.0)])
    assert _match_shaper_freq_hz(shaper, klipper_graph, "smooth_mzv") == (58.0, "MZV")

    measured = {"x_fits": {"SMOOTH_MZV": {"freq_hz": 59.6}, "MZV": {"freq_hz": 59.4}}, "x_recommended": "smooth_mzv"}
    detail = _axis_detail(measured, "x", kalico_graph, max_shaper_freq_hz({}))
    assert detail["x_type_match"] is True and detail["predicted_x_recommended"] == "SMOOTH_MZV"
    assert set(detail["x_fit_errors_pct"]) == {"SMOOTH_MZV", "MZV"}


def _sdof_psd(zeta: float, f_n: float = 60.0, step: float = 0.01):
    import numpy as np

    f = np.arange(5.0, 220.0, step)
    r = f / f_n
    return f, 1.0 / ((1.0 - r**2) ** 2 + (2.0 * zeta * r) ** 2)


@pytest.mark.parametrize("zeta", [0.02, 0.03, 0.05])
def test_shaketune_damping_reads_0p644_of_half_power_on_one_peak(zeta: float) -> None:
    """Shake&Tune reads the band at peak/sqrt(2) of the PSD and converts it as a half-power band.

    For one lightly damped peak, |H|^2 / peak = zeta^2 / ((1 - r)^2 + zeta^2), so the band at level L
    is 2 zeta sqrt(1/L - 1): at L = 1/2 (half power) it is 2 zeta, at L = 1/sqrt(2) it is
    2 zeta sqrt(sqrt(2) - 1). The printed value is therefore 0.644 zeta.
    """
    import math

    from printsim.fea.klipper_shaper import estimate_psd_damping_ratio, estimate_shaketune_damping_ratio

    f, psd = _sdof_psd(zeta)
    assert estimate_psd_damping_ratio(f, psd) == pytest.approx(zeta, rel=0.01)
    assert estimate_shaketune_damping_ratio(f, psd) == pytest.approx(
        math.sqrt(math.sqrt(2.0) - 1.0) * zeta, rel=0.01
    )


def test_shaketune_damping_is_none_without_both_band_edges() -> None:
    import numpy as np

    from printsim.fea.klipper_shaper import estimate_shaketune_damping_ratio

    f = np.linspace(5.0, 200.0, 400)
    assert estimate_shaketune_damping_ratio(f, f.copy()) is None  # peak at the last bin
    assert estimate_shaketune_damping_ratio(f, np.ones_like(f)) is None  # flat: no edge below


def test_damping_estimator_defaults_and_validation() -> None:
    from printsim.kb.shaper_benchmarks import damping_estimator, measured_consistency_errors

    assert damping_estimator({"evidence": "shaketune_graph"}) == "shaketune"
    assert damping_estimator({"evidence": "klipper_graph", "firmware": {"tool": "shaketune"}}) == "shaketune"
    assert damping_estimator({"evidence": "raw_csv"}) == "half_power"
    assert (
        damping_estimator({"evidence": "discord_report", "measured": {"damping_estimator": "Shaketune"}})
        == "shaketune"
    )
    with pytest.raises(ValueError, match="damping_estimator"):
        damping_estimator({"id": "t", "measured": {"damping_estimator": "eyeballed"}})
    errs = measured_consistency_errors(
        {"id": "t", "measured": {"x_damping_ratio": 0.7, "damping_estimator": "eyeballed"}}
    )
    assert any("x_damping_ratio" in e for e in errs) and any("damping_estimator" in e for e in errs)


def test_predicted_damping_is_read_the_way_the_row_was_measured() -> None:
    """On a clean single-peak graph PrintSim's PSD, measured through Klipper's window, reads like a real
    measurement of one resonance: half power a little above the true 0.06 at 60 Hz, and Shake&Tune
    about 0.64 x the true value, widened by the window."""
    from printsim.fea.klipper_shaper import calibrate_axis_shapers
    from printsim.fea.psd_damping_reading import read_damping_ratio
    from printsim.kb.shaper_benchmarks import _axis_detail, predicted_damping_as_measured

    graph = calibrate_axis_shapers(
        axis="X", primary_freq_hz=60.0, psd_damping_ratio=0.06, include_step_response=False
    )
    hp = predicted_damping_as_measured(graph, "half_power")
    st = predicted_damping_as_measured(graph, "shaketune")
    assert float(graph.damping_ratio) == pytest.approx(0.06, rel=0.05)  # PrintSim's own PSD, no window
    assert hp == pytest.approx(read_damping_ratio(60.0, 0.06, "half_power"), rel=0.03)
    assert st == pytest.approx(read_damping_ratio(60.0, 0.06, "shaketune"), rel=0.03)
    assert 0.6436 * 0.06 < st < 0.6436 * hp * 1.05

    detail = _axis_detail({"x_damping_ratio": 0.05}, "x", graph, estimator="shaketune")
    assert detail["x_damping_estimator"] == "shaketune"
    assert detail["predicted_x_damping_ratio"] == pytest.approx(st, abs=1e-4)
    assert detail["predicted_x_damping_ratio_half_power"] == pytest.approx(float(graph.damping_ratio), abs=1e-4)
    assert detail["x_damping_error_pct"] == pytest.approx(100.0 * (st - 0.05) / 0.05, abs=0.3)
    # rows without a measured damping ratio carry no damping numbers
    bare = _axis_detail({}, "x", graph)
    assert bare["x_damping_error_pct"] is None and bare["predicted_x_damping_ratio"] is None


def test_firmware_max_smoothing_reaches_the_rows_spec(tmp_path) -> None:
    """``firmware.max_smoothing_mm`` becomes ``kinematics.shaper_max_smoothing_mm`` for that row only."""
    from printsim.engine import evaluate_printer
    from printsim.kb.shaper_benchmarks import max_smoothing_mm

    assert max_smoothing_mm({}) is None and max_smoothing_mm({"firmware": {"name": "kalico"}}) is None
    assert max_smoothing_mm({"firmware": {"max_smoothing_mm": 0.2}}) == 0.2
    fw = {"name": "kalico", "run_date": "2026-03-01"}
    machines = [
        _gold_entry(id="t_plain", gold=False, firmware=dict(fw)),
        _gold_entry(id="t_limited", gold=False, firmware=dict(fw, max_smoothing_mm=0.1)),
    ]
    rep = run_shaper_benchmarks(manifest_path=_write_manifest(tmp_path / "ms.yaml", machines), include_sweeps=False)
    rows = {r["id"]: r for r in rep["machines"]}
    assert "max_smoothing_mm" not in rows["t_plain"]
    assert rows["t_limited"]["max_smoothing_mm"] == 0.1

    spec = build_benchmark_spec(machines[1])
    # whichever rule the row runs under (a Kalico run before 2026-11-02 runs as legacy Klipper)
    spec.kinematics.shaper_firmware = rows["t_limited"]["shaper_firmware"]  # type: ignore[assignment]
    spec.kinematics.shaper_max_smoothing_mm = 0.1
    g = evaluate_printer(spec, include_advanced_analysis=False).modal_fea.shaper_graph_x
    assert g.max_smoothing_mm == 0.1
    assert rows["t_limited"]["predicted_rec_x"] == f"{g.recommended_shaper}@{g.recommended_freq_hz:.1f}"


def test_rows_record_max_smoothing_only_as_a_firmware_setting() -> None:
    """A run's max_smoothing belongs in the row's ``firmware`` block (recorded only when the source
    shows it), within the firmware's own range, never as a spec override."""
    for entry in load_shaper_benchmarks()["machines"]:
        fw = entry.get("firmware") or {}
        if "max_smoothing_mm" in fw:
            assert float(fw["max_smoothing_mm"]) >= 0.05, entry["id"]
        assert "shaper_max_smoothing_mm" not in ((entry.get("overrides") or {}).get("kinematics") or {}), entry["id"]


def test_predicted_damping_is_measured_through_klippers_window_and_test_end() -> None:
    """PrintSim's predicted PSD goes through the same measurement as the row's before it is read: the
    test's end frequency comes from the firmware and its run date, the Welch window widens a
    low-frequency peak, and a peak near an unrecorded test end is shown but not compared."""
    from printsim.fea.klipper_shaper import calibrate_axis_shapers
    from printsim.fea.psd_damping_reading import read_damping_ratio
    from printsim.kb.shaper_benchmarks import _axis_detail, predicted_damping_as_measured, resonance_test_max_freq_hz

    assert resonance_test_max_freq_hz({"firmware": {"name": "klipper", "run_date": "2024-07-14"}}) == (
        pytest.approx(10000.0 / 75.0),
        False,
    )
    assert resonance_test_max_freq_hz({"firmware": {"name": "klipper", "run_date": "2025-07-14"}}) == (135.0, False)
    assert resonance_test_max_freq_hz({"firmware": {"name": "kalico"}}) == (135.0, False)
    assert resonance_test_max_freq_hz({"firmware": {"test_max_freq_hz": 200}}) == (200.0, True)

    # One clean peak: the prediction reads like a real measurement of a peak of the same damping.
    g = calibrate_axis_shapers(axis="X", primary_freq_hz=40.0, psd_damping_ratio=0.05, include_step_response=False)
    for est in ("shaketune", "half_power"):
        assert predicted_damping_as_measured(g, est) == pytest.approx(read_damping_ratio(40.0, 0.05, est), rel=0.03)
    # The window widens it: Shake&Tune reads 0.043 for 0.05 at 40 Hz, not 0.644 * 0.05 = 0.032.
    assert predicted_damping_as_measured(g, "shaketune") > 1.25 * 0.6436 * 0.05

    row = _axis_detail({"x_peak_hz": 40.0, "x_damping_ratio": 0.06}, "x", g, estimator="shaketune")
    assert row["predicted_x_damping_ratio_true"] == pytest.approx(0.05)
    # a Shake&Tune 0.06 at 40 Hz is a resonance of 0.081 (true 0.08 reads 0.059 there)
    assert row["measured_x_damping_ratio_true"] == pytest.approx(0.081, abs=0.003)
    assert row["x_damping_error_pct"] is not None and row["x_damping_skipped"] is None

    hi = calibrate_axis_shapers(axis="X", primary_freq_hz=132.0, psd_damping_ratio=0.05, include_step_response=False)
    near = _axis_detail({"x_peak_hz": 132.0, "x_damping_ratio": 0.05}, "x", hi, estimator="shaketune")
    assert near["x_damping_error_pct"] is None and "test's end" in near["x_damping_skipped"]
    recorded = _axis_detail(
        {"x_peak_hz": 132.0, "x_damping_ratio": 0.05}, "x", hi, estimator="shaketune", test_max_freq_hz=(200.0, True)
    )
    assert recorded["x_damping_error_pct"] is not None
    # Stopping the test at 135 Hz cuts the upper half of a 132 Hz peak: it reads narrower.
    for est in ("shaketune", "half_power"):
        assert predicted_damping_as_measured(hi, est, 135.0) < 0.8 * predicted_damping_as_measured(hi, est, 200.0)


def test_explicit_raw_shaper_uses_spectral_peak_and_unknown_uses_modal_fallback():
    from types import SimpleNamespace

    from printsim.kb.shaper_benchmarks import _match_shaper_freq_hz

    axis = SimpleNamespace(effective_freq_hz=42.5)
    graph = SimpleNamespace(peak_freq_hz=37.0, candidates=())
    assert _match_shaper_freq_hz(axis, graph, "RAW") == (37.0, "RAW")
    assert _match_shaper_freq_hz(axis, graph, None) == (42.5, "RAW")
    assert _match_shaper_freq_hz(axis, None, "RAW") == (42.5, "RAW")


def test_stock_trident_replay_at_documented_gauge_bounds():
    from printsim.fea.components import belt_operating_pretension_n

    machines = {e["id"]: e for e in load_shaper_benchmarks()["machines"]}
    hot_id, cold_id = ("voron_trident_300_jeffk_" + state for state in ("hot", "cold"))
    cold, hot = (build_benchmark_spec(machines[mid]) for mid in (cold_id, hot_id))
    graph_y = machines[cold_id]["measured"]
    assert graph_y["y_damping_ratio"] == 0.076
    assert graph_y["y_fits"]["MZV"]["smoothing"] == 0.175
    assert cold.gantry.belt.pretension_n == hot.gantry.belt.pretension_n
    assert cold.gantry.belt.pretension_set_temp_c == hot.frame.chamber_temp_c
    assert 0 < belt_operating_pretension_n(cold) < 8.90  # independently bounded by the cold dial
    assert hot.gantry.belt.pretension_n == pytest.approx((13.34 + (13.34 + 15.57) / 2) / 2, abs=0.005)
    assert cold.kinematics.shaper_pulse_only and cold.kinematics.shaper_accel_per_hz_mm_s2 == 100.0
    results = run_shaper_benchmarks(machine_ids=[cold_id, hot_id])["machines"]
    rows = {r["id"]: r for r in results}
    for mid, limits in ((hot_id, (0.10, 0.12)), (cold_id, (0.12, 0.22))):
        for axis, limit in zip(("x", "y"), limits):
            assert rows[mid][f"predicted_{axis}_hz"] == pytest.approx(rows[mid][f"measured_{axis}_hz"], rel=limit)
    assert rows[hot_id]["predicted_y_hz"] > rows[cold_id]["predicted_y_hz"]


def test_shaketune_replays_the_same_spectrum_for_reading_and_filter_design():
    import numpy as np
    from printsim.fea.klipper_shaper import calibrate_axis_shapers, estimate_shaketune_damping_ratio, refit_axis_shapers
    from printsim.fea.psd_damping_reading import klipper_bin_hz

    args = dict(axis="Y", primary_freq_hz=38.0, psd_damping_ratio=0.08, shaper_names=["MZV"],
                shaper_firmware="klipper_legacy", include_step_response=False, include_zv_readiness=False)
    g = calibrate_axis_shapers(**args, shaketune_test_max_freq_hz=135.0)
    assert np.diff(g.freqs_hz) == pytest.approx(klipper_bin_hz())
    expected = estimate_shaketune_damping_ratio(g.freqs_hz, g.raw_psd)
    assert 0.04 < expected < 0.08 and g.shaper_damping_ratio == pytest.approx(expected)
    native = calibrate_axis_shapers(**args, freqs_hz=g.freqs_hz, raw_psd=g.raw_psd, damping_ratio=expected)
    replay = calibrate_axis_shapers(**args, freqs_hz=g.freqs_hz, raw_psd=g.raw_psd, shaketune_test_max_freq_hz=135.0)
    for fitted in (native, replay, refit_axis_shapers(g, "klipper_legacy")):
        assert fitted.recommended_freq_hz == pytest.approx(g.recommended_freq_hz)
        assert fitted.raw_psd == pytest.approx(g.raw_psd)
    flat = calibrate_axis_shapers(**args, freqs_hz=g.freqs_hz, raw_psd=np.ones_like(g.raw_psd),
                                  shaketune_test_max_freq_hz=135.0)
    assert flat.shaper_damping_ratio == 0.1


def test_motor_preset_replaces_base_hardware_and_preserves_driver_settings():
    from printsim.schema import StepperSpec
    motor = StepperSpec(preset_id="ldo_09deg_2004mah")
    assert motor.steps_per_rev == 400 and motor.holding_torque_nm == pytest.approx(0.4)
    machines = {e["id"]: e for e in load_shaper_benchmarks()["machines"]}
    for state in ("cold", "hot"):
        replay = build_benchmark_spec(machines[f"voron_trident_300_jeffk_{state}"])
        actual = replay.kinematics.xy_stepper
        assert actual.run_current_a == 1 and actual.supply_voltage_v == 24
        assert actual.rotor_inertia_kg_m2 == pytest.approx(7.1e-6)
        assert actual.pole_pairs * actual.effective_holding_torque_nm == pytest.approx(20.0)

"""Empirical Pressure Advance (CAL-16) benchmark validation across Direct-Drive and Bowden touchstones.

Validates PrintSim's first-principles filament-path compliance + 2D PDE melt-flow PA model
against real tuned Klipper, Kalico, OrcaSlicer (`enable_pressure_advance=1`), PrusaSlicer
(`M572`), Bambu Studio, and Discord community measurements across:
- Direct-drive printers: Voron StealthBurner/CW2, Voron Anthead, XOL/Sherpa Mini, VzBoT
  CNC HextrudORT, RatRig Orbiter v2.0 + Rapido, Monolith Trinity 1.6 micro-Bowden,
  Sovol SV08 MAX, Qidi Q1 Pro, Bambu X1C/P1S, and Prusa MK3.5 Nextruder (0.4 & 0.6 mm).
- Bowden printers: Prusa MINIIS (~280 mm PTFE), Klipper Reference (~420 mm single gear),
  and Voron / Ellis Reference (450-500 mm dual gear).
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from printsim.schema.printer import (
    ExtruderSpec,
    FrameSpec,
    HOTEND_CATALOG,
    HotendSpec,
    PrinterSpec,
    ToolheadSpec,
)
from printsim.schema.printdb_bridge import get_record_specs
from printsim.thermal.pressure_advance import (
    _EXTRUDER_NIP_ABOVE_BASE_MM,
    _HOTEND_HB_INLET_BELOW_PORT0_MM,
    resolve_filament_path_length_mm,
    simulate_pressure_advance,
)


@dataclass(frozen=True)
class PABenchmarkCase:
    name: str
    toolhead_preset: str
    extruder_preset: str
    hotend_id: str
    nozzle_mm: float
    extruder_type: str
    path_mm: float
    bowden_len_mm: float
    bowden_id_mm: float
    bowden_bend_deg: float
    chamber_c: float
    gear_ratio: float
    filament_id: str
    temp_c: float
    flow_mm3_s: float
    measured_pa_s: float
    source: str


_EMPIRICAL_PA_BENCHMARKS: tuple[PABenchmarkCase, ...] = (
    # --- Direct-Drive Benchmarks (N = 18) ---
    PABenchmarkCase(
        "Voron SB+CW2 Revo ABS 250C",
        "stealthburner", "cw2_integrated", "e3d_revo_voron", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 50.0, 5.0,
        "abs", 250.0, 12.0, 0.040,
        "Voron Design Docs / TeamFDM StealthBurner CW2",
    ),
    PABenchmarkCase(
        "Voron Anthead Sherpa Rapido2 ABS",
        "anthead", "sherpa_mini", "phaetus_rapido_2_hf", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 55.0, 5.0,
        "abs", 255.0, 12.0, 0.0575,
        "VORONDesign Discord #1559984433971593346 (@wes5276)",
    ),
    PABenchmarkCase(
        "XOL Sherpa Rapido2 ABS 250C",
        "xol_compact", "sherpa_mini", "phaetus_rapido_2_hf", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 45.0, 5.0,
        "abs", 250.0, 15.0, 0.036,
        "Ellis Print Tuning Guide / Voron XOL+Sherpa DD",
    ),
    PABenchmarkCase(
        "VzBoT CNC HextrudORT Goliath ABS",
        "vz_printhead_cnc", "vz_hextrudort_cnc", "mellow_goliath_air", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 35.0, 6.0,
        "abs", 270.0, 35.0, 0.025,
        "VzBoT Community HextrudORT CNC + Goliath Klipper",
    ),
    PABenchmarkCase(
        "RatRig Orbiter2 Rapido ABS 243C",
        "custom", "orbiter_v2", "phaetus_rapido_2_hf", 0.4,
        "direct_drive", 34.0, 400.0, 2.0, 180.0, 45.0, 7.5,
        "abs", 243.0, 18.0, 0.030,
        "OrcaSlicer Generic ABS @RatRig.json (en=['1'])",
    ),
    PABenchmarkCase(
        "RatRig Orbiter2 Rapido ASA 260C",
        "custom", "orbiter_v2", "phaetus_rapido_2_hf", 0.4,
        "direct_drive", 34.0, 400.0, 2.0, 180.0, 45.0, 7.5,
        "asa", 260.0, 19.0, 0.033,
        "OrcaSlicer Generic ASA @RatRig.json (en=['1'])",
    ),
    PABenchmarkCase(
        "RatRig Orbiter2 Rapido PETG 235C",
        "custom", "orbiter_v2", "phaetus_rapido_2_hf", 0.4,
        "direct_drive", 34.0, 400.0, 2.0, 180.0, 25.0, 7.5,
        "petg", 235.0, 11.0, 0.045,
        "OrcaSlicer Generic PETG @RatRig.json (en=['1'])",
    ),
    PABenchmarkCase(
        "RatRig Orbiter2 Rapido PLA 200C",
        "custom", "orbiter_v2", "phaetus_rapido_2_hf", 0.4,
        "direct_drive", 34.0, 400.0, 2.0, 180.0, 25.0, 7.5,
        "pla", 200.0, 20.0, 0.050,
        "OrcaSlicer Generic PLA @RatRig.json (en=['1'])",
    ),
    PABenchmarkCase(
        "Monolith Trinity DAV Sherpa PLA",
        "trinity_1_6_dav", "sherpa_mini", "trianglelab_dragon_ace_volcano", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 25.0, 5.0,
        "pla", 215.0, 18.0, 0.053,
        "Monolith Discord #1573777264703705172 (@naytmare1)",
    ),
    PABenchmarkCase(
        "Monolith DualPA PETG 240C",
        "custom", "sherpa_mini", "phaetus_dragon_hf", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 25.0, 5.0,
        "petg", 240.0, 12.0, 0.056,
        "Monolith DualPA Thread #1571828505187065866 (@ONBOX_CREATIONS)",
    ),
    PABenchmarkCase(
        "Sovol SV08 MAX PLA 230C",
        "rx_toolhead_v55", "bambu_h2s_integrated", "bambu_h2d_hotend", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 25.0, 5.89,
        "pla", 230.0, 21.0, 0.036,
        "OrcaSlicer Generic PLA @Sovol SV08 MAX.json (en=1)",
    ),
    PABenchmarkCase(
        "Sovol SV08 MAX PETG 255C",
        "rx_toolhead_v55", "bambu_h2s_integrated", "bambu_h2d_hotend", 0.4,
        "direct_drive", 50.0, 400.0, 2.0, 180.0, 25.0, 5.89,
        "petg", 255.0, 15.0, 0.048,
        "OrcaSlicer Generic PETG @Sovol SV08 MAX.json (en=1)",
    ),
    PABenchmarkCase(
        "Qidi Q1 Pro ABS 255C 0.4",
        "custom", "orbiter_v2", "phaetus_dragon_hf", 0.4,
        "direct_drive", 34.0, 400.0, 2.0, 180.0, 55.0, 9.5,
        "abs", 255.0, 15.0, 0.035,
        "OrcaSlicer Bambu/Generic ABS @Qidi Q1 Pro 0.4.json (en=['1'])",
    ),
    PABenchmarkCase(
        "Qidi Q1 Pro PETG 240C 0.4",
        "custom", "orbiter_v2", "phaetus_dragon_hf", 0.4,
        "direct_drive", 34.0, 400.0, 2.0, 180.0, 25.0, 9.5,
        "petg", 240.0, 12.0, 0.042,
        "OrcaSlicer Qidi PETG 0.4 (en=['1'])",
    ),
    PABenchmarkCase(
        "Bambu P1S/X1C PLA 220C",
        "custom", "bambu_h2s_integrated", "bambu_x1_hotend", 0.4,
        "direct_drive", 28.0, 400.0, 2.0, 180.0, 30.0, 5.89,
        "pla", 220.0, 15.0, 0.025,
        "Bambu Lab Flow Dynamics K-factor (0.020-0.025 s)",
    ),
    PABenchmarkCase(
        "Bambu X1C PETG 255C",
        "custom", "bambu_h2s_integrated", "bambu_x1_hotend", 0.4,
        "direct_drive", 28.0, 400.0, 2.0, 180.0, 30.0, 5.89,
        "petg", 255.0, 15.0, 0.040,
        "Bambu Lab PETG Basic @BBL X1C (K=0.040)",
    ),
    PABenchmarkCase(
        "Prusa MK3.5 Nextruder PLA 0.4",
        "custom", "orbiter_v2", "e3d_revo_voron", 0.4,
        "direct_drive", 30.0, 400.0, 2.0, 180.0, 25.0, 10.0,
        "pla", 215.0, 15.0, 0.035,
        "PrusaResearch/1.9.11.ini @MK3.5 M572 S0.035",
    ),
    PABenchmarkCase(
        "Prusa MK3.5 Nextruder PLA 0.6",
        "custom", "orbiter_v2", "e3d_revo_voron", 0.6,
        "direct_drive", 30.0, 400.0, 2.0, 180.0, 25.0, 10.0,
        "pla", 215.0, 15.0, 0.018,
        "PrusaResearch/1.9.11.ini @MK3.5 0.6 nozzle M572 S0.018",
    ),
    # --- Bowden Benchmarks (N = 4) ---
    PABenchmarkCase(
        "Prusa MINIIS 280mm Bowden PLA",
        "custom", "bowden_remote", "e3d_v6_groove", 0.4,
        "bowden", 20.0, 280.0, 1.9, 90.0, 25.0, 3.0,
        "pla", 215.0, 15.0, 0.300,
        "PrusaResearch/1.9.11.ini @MINIIS M572 S0.3",
    ),
    PABenchmarkCase(
        "Klipper Bowden 420mm PLA 210C",
        "custom", "auto", "e3d_v6_groove", 0.4,
        "bowden", 20.0, 420.0, 2.0, 180.0, 25.0, 1.0,
        "pla", 210.0, 12.0, 0.450,
        "Klipper Pressure_Advance.md / Ellis Guide 420 mm single gear",
    ),
    PABenchmarkCase(
        "Voron Bowden 450mm ABS 245C",
        "custom", "orbiter_v2", "e3d_v6_groove", 0.4,
        "bowden", 20.0, 450.0, 2.0, 180.0, 40.0, 3.0,
        "abs", 245.0, 12.0, 0.550,
        "Voron Design Documentation 450 mm Bowden ABS",
    ),
    PABenchmarkCase(
        "Klipper/Ellis Bowden 500mm ABS",
        "custom", "orbiter_v2", "e3d_v6_groove", 0.4,
        "bowden", 20.0, 500.0, 2.0, 180.0, 40.0, 3.0,
        "abs", 245.0, 12.0, 0.600,
        "Klipper Pressure_Advance.md / Ellis Guide 500 mm Bowden ABS",
    ),
)


def _spec_for_case(case: PABenchmarkCase) -> PrinterSpec:
    hd = dict(HOTEND_CATALOG[case.hotend_id])
    hd["nozzle_diameter_mm"] = case.nozzle_mm
    if case.chamber_c > 25.0:
        hd["ambient_temp_c"] = case.chamber_c
    return PrinterSpec(
        frame=FrameSpec(chamber_temp_c=case.chamber_c),
        toolhead=ToolheadSpec(
            preset_id=case.toolhead_preset,
            extruder=ExtruderSpec(
                preset_id=case.extruder_preset,
                type=case.extruder_type,
                gear_ratio=case.gear_ratio,
                filament_path_length_mm=case.path_mm,
                bowden_tube_length_mm=case.bowden_len_mm,
                bowden_tube_id_mm=case.bowden_id_mm,
            ),
            hotend=HotendSpec(**hd),
        ),
    )


def test_empirical_pressure_advance_benchmark_mape():
    """CAL-16: Verify < 20% MAPE across 22 real-world Direct-Drive + Bowden touchstones."""
    dd_errors: list[float] = []
    bw_errors: list[float] = []

    for case in _EMPIRICAL_PA_BENCHMARKS:
        spec = _spec_for_case(case)
        rep = simulate_pressure_advance(
            spec,
            filament_id=case.filament_id,
            target_temp_c=case.temp_c,
            reference_flow_mm3_s=case.flow_mm3_s,
            bowden_bend_angle_deg=case.bowden_bend_deg,
        )
        assert rep is not None, f"PA solver returned None for {case.name}"
        abs_pct_err = 100.0 * abs(rep.pressure_advance_s - case.measured_pa_s) / case.measured_pa_s
        assert abs_pct_err <= 45.0, (
            f"{case.name}: pred={rep.pressure_advance_s:.4f}s vs meas={case.measured_pa_s:.4f}s "
            f"(err={abs_pct_err:.1f}%)"
        )
        if case.extruder_type == "bowden":
            bw_errors.append(abs_pct_err)
        else:
            dd_errors.append(abs_pct_err)

    all_errors = dd_errors + bw_errors
    overall_mape = sum(all_errors) / len(all_errors)
    dd_mape = sum(dd_errors) / len(dd_errors)
    bw_mape = sum(bw_errors) / len(bw_errors)

    assert len(dd_errors) >= 15
    assert len(bw_errors) >= 4
    assert overall_mape < 20.0, f"Overall MAPE={overall_mape:.1f}% exceeds 20% target"
    assert dd_mape < 20.0, f"Direct-drive MAPE={dd_mape:.1f}% exceeds 20% target"
    assert bw_mape < 20.0, f"Bowden MAPE={bw_mape:.1f}% exceeds 20% target"


def test_catalog_toolhead_filament_path_resolution():
    """Catalog toolheads resolve CAD nip-to-heatbreak lengths automatically unless explicitly overridden."""
    cases = [
        ("stealthburner", "cw2_integrated", "e3d_revo_voron", 44.95),
        ("xol_compact", "sherpa_mini", "phaetus_rapido_2_hf", 40.92),
        ("vz_printhead_cnc", "vz_hextrudort_cnc", "mellow_goliath_air", 42.0),
        ("trinity_1_6_dav", "sherpa_mini", "trianglelab_dragon_ace_volcano", 90.2),
        ("rx_toolhead_v55", "bambu_h2s_integrated", "bambu_h2d_hotend", 31.19),
    ]
    for th_p, ex_p, he_id, expected_mm in cases:
        hd = dict(HOTEND_CATALOG[he_id])
        spec = PrinterSpec(
            toolhead=ToolheadSpec(
                preset_id=th_p,
                extruder=ExtruderSpec(preset_id=ex_p),
                hotend=HotendSpec(**hd),
            )
        )
        assert resolve_filament_path_length_mm(spec) == pytest.approx(expected_mm, abs=0.25)

    # Explicit user path override must be preserved verbatim
    custom = PrinterSpec(
        toolhead=ToolheadSpec(
            preset_id="stealthburner",
            extruder=ExtruderSpec(preset_id="cw2_integrated", filament_path_length_mm=33.5),
            hotend=HotendSpec(**HOTEND_CATALOG["e3d_revo_voron"]),
        )
    )
    assert resolve_filament_path_length_mm(custom) == pytest.approx(33.5, abs=1e-9)

    # Generic custom toolhead preserves the 50.0 mm schema default; default stealthburner resolves CAD path
    assert resolve_filament_path_length_mm(PrinterSpec(toolhead=ToolheadSpec(preset_id="custom"))) == pytest.approx(50.0, abs=1e-9)
    assert resolve_filament_path_length_mm(PrinterSpec()) == pytest.approx(49.25, abs=0.05)


def test_cad_path_constants_match_printdb():
    """Built-in CAD nip and heatbreak inlet fallback dicts match PrintDB reference constants."""
    ref = get_record_specs("references/dynamics/pressure-advance-compliance-benchmarks", si=False)
    if not ref:
        pytest.skip("PrintDB not installed")
    for eid, val in _EXTRUDER_NIP_ABOVE_BASE_MM.items():
        assert float(ref[f"extruder_nip_{eid}_mm"]) == pytest.approx(val, rel=1e-6)
    for hid, val in _HOTEND_HB_INLET_BELOW_PORT0_MM.items():
        assert float(ref[f"hotend_hb_inlet_{hid}_mm"]) == pytest.approx(val, rel=1e-6)

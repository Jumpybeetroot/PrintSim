"""Fine detail, the second mode's share at the nozzle, and the belt heat check (simulation only).

`printsim.fea.kalico_fine_detail` reimplements Kalico's fine-detail path check
(`scripts/sim_awd_corexy.py --paths`) and interpolates Kalico's published tables;
`printsim.fea.kalico_second_mode` reimplements Kalico's two-mode share (`ring_analysis.py`). The
reference numbers are Kalico's own (`README_AWD.md`, "Checked on fine detail" and "Reading the
share off a resonance graph"), on the Monolith presets as PrintSim gives them. Nothing here is
hardware-verified: the tests check the reimplementation, the tables and the direction of each
dependence, not that a machine reaches the figures.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from printsim.fea import kalico_fine_detail as fd
from printsim.fea import kalico_second_mode as sm
from printsim.fea import kalico_usable_accel as ua

# Y axis of Kalico's two Monolith presets as PrintSim gives them (locked-rotor belt frequency, damping)
AWD_Y = (98.7, 0.05)
TWO_WD_Y = (74.5, 0.05)


def _recommended(f: float, z: float, bed: float, err: float | None) -> tuple[ua.Kernel, float, ua.Kernel]:
    """Kalico's --paths setup: smooth_mzv at its stock max_accel, smooth_flatness at the rule's window."""
    anchor = ua.smooth_mzv_kernel(f)
    a_ref = fd.stock_smoother_max_accel(anchor)
    rec = ua.stretch_comp_recommendation(f, z, anchor, a_ref, bed_spread=bed, mapped_spread=err)
    assert rec["best"] is not None
    return anchor, a_ref, ua.smooth_flatness_kernel(f, z, rec["best"]["window"])


def _check(machine: tuple[float, float], bed: float, err: float | None, share: float = 0.0) -> dict:
    f, z = machine
    anchor, a_ref, cand = _recommended(f, z, bed, err)
    second = {"freq": 1.4 * f, "zeta": z, "share": share, "spread": fd.PATH_SECOND_SPREAD} if share else None
    return fd.fine_detail_check(f, z, anchor, a_ref, cand, bed, bed if err is None else err, second=second)


# ---------------------------------------------------------------------------------------------
# Kalico's reference tables, reproduced by the reimplemented path check (about 10%, ranges as given)
# ---------------------------------------------------------------------------------------------

# (machine, bed spread, map error, second-mode share, (low, high)) from README_AWD.md, 300 mm/s
# (the ±5% fine-detail rows span 150-500 mm/s; their second-mode rows are at 300 mm/s)
REFERENCE_CASES = [
    (AWD_Y, 0.05, None, 0.0, (1.12, 1.25)),
    (AWD_Y, 0.05, 0.03, 0.0, (1.50, 1.62)),
    (AWD_Y, 0.05, 0.02, 0.0, (1.88, 2.00)),
    (TWO_WD_Y, 0.05, None, 0.0, (1.25, 1.25)),
    (TWO_WD_Y, 0.05, 0.03, 0.0, (1.38, 1.50)),
    (AWD_Y, 0.05, 0.03, 0.30, (1.25, 1.38)),
    (AWD_Y, 0.05, 0.02, 0.50, (1.00, 1.12)),
    (AWD_Y, 0.123, None, 0.0, (0.88, 0.88)),
    (AWD_Y, 0.123, 0.05, 0.0, (1.38, 1.50)),
    (AWD_Y, 0.123, 0.03, 0.0, (2.12, 2.12)),
    (AWD_Y, 0.123, 0.02, 0.0, (2.50, 3.00)),
    (TWO_WD_Y, 0.123, 0.05, 0.0, (1.38, 1.50)),
    (TWO_WD_Y, 0.123, 0.03, 0.0, (2.12, 2.12)),
    (AWD_Y, 0.03, None, 0.0, (1.40, 1.50)),
    (AWD_Y, 0.03, 0.02, 0.0, (1.60, 1.75)),
    (AWD_Y, 0.123, 0.03, 0.15, (1.88, 2.00)),
    (AWD_Y, 0.123, 0.03, 0.30, (1.62, 1.75)),
    (AWD_Y, 0.123, 0.02, 0.30, (1.50, 1.88)),
    (AWD_Y, 0.123, 0.05, 0.50, (1.12, 1.12)),
]


@pytest.mark.parametrize("machine,bed,err,share,expected", REFERENCE_CASES)
def test_path_check_reproduces_kalicos_fine_detail_tables(machine, bed, err, share, expected) -> None:
    res = _check(machine, bed, err, share)
    lo, hi = expected
    assert 0.9 * lo <= res["detail_gain"] <= 1.1 * hi, res["holds"]


def test_fine_detail_holds_less_than_the_plain_corner() -> None:
    res = _check(AWD_Y, 0.123, 0.05)
    assert res["detail_gain"] < res["corner_gain"]
    assert res["detail_path"] != fd.PATH_CORNER


def test_a_map_raises_the_fine_detail_figure() -> None:
    no_map = _check(AWD_Y, 0.123, None)["detail_gain"]
    five = _check(AWD_Y, 0.123, 0.05)["detail_gain"]
    three = _check(AWD_Y, 0.123, 0.03)["detail_gain"]
    assert no_map < 1.0 < five < three  # no gain without a map
    # The interpolation says the same
    g = [fd.interpolate_fine_detail_gain(0.123, e)["gain"] for e in (None, 0.05, 0.03, 0.02)]
    assert g == sorted(g) and g[0] < 1.0


def test_a_second_mode_lowers_the_fine_detail_figure() -> None:
    clean = _check(AWD_Y, 0.123, 0.03)["detail_gain"]
    strong = _check(AWD_Y, 0.123, 0.03, share=0.5)["detail_gain"]
    assert strong < clean
    g = [fd.interpolate_fine_detail_gain(0.123, 0.03, c)["gain"] for c in (0.0, 0.15, 0.3, 0.5)]
    assert g == sorted(g, reverse=True)


def test_interpolation_reproduces_the_table_entries_and_says_what_it_held() -> None:
    for bed, table in ((0.05, fd.FINE_DETAIL_TABLE_BED_5), (0.123, fd.FINE_DETAIL_TABLE_BED_123)):
        for err, rng in table.items():
            assert fd.interpolate_fine_detail_gain(bed, err)["gain"] == pytest.approx(sum(rng) / 2, abs=1e-3)
    assert fd.interpolate_fine_detail_gain(0.03, None)["gain"] == pytest.approx(1.45, abs=1e-3)
    lo, hi = fd.FINE_DETAIL_TABLE_BED_3[0.02]
    assert lo <= fd.interpolate_fine_detail_gain(0.03, 0.02)["gain"] <= hi
    # No map, the gain falls as the bed widens; between the tables a map's worth is blended
    no_map = [fd.interpolate_fine_detail_gain(b, None)["gain"] for b in (0.03, 0.05, 0.08, 0.123)]
    assert no_map == sorted(no_map, reverse=True)
    mid = fd.interpolate_fine_detail_gain(0.08, 0.05)["gain"]
    assert no_map[2] < mid < fd.interpolate_fine_detail_gain(0.123, 0.05)["gain"]
    # Second mode, shares > 0: within the ranges on the ±12.3% bed; on the ±5% bed within 6% of them
    # (the fine-detail row spans 150-500 mm/s and is scaled by the 300 mm/s runs' ratio)
    for bed, tables, tol in (
        (0.123, fd.FINE_DETAIL_SECOND_MODE_TABLE_BED_123, 0.0),
        (0.05, fd.FINE_DETAIL_SECOND_MODE_TABLE_BED_5, 0.06),
    ):
        for share, row in tables.items():
            if share == 0.0:
                continue
            for err, (lo, hi) in row.items():
                got = fd.interpolate_fine_detail_gain(bed, err, share)["gain"]
                assert (1 - tol) * lo - 1e-3 <= got <= (1 + tol) * hi + 1e-3, (bed, share, err, got)
    assert fd.interpolate_fine_detail_gain(0.123, 0.03)["held"] == []
    assert fd.interpolate_fine_detail_gain(0.05, 0.02)["held"] == []
    out = fd.interpolate_fine_detail_gain(0.015, 0.001, 0.7, share_ratio=2.0)
    assert set(out["held"]) == {"bed_spread", "map_error", "share", "share_ratio"}
    assert "nearest" in fd.interpolation_note(out["held"])


def test_run_on_request_replaces_the_interpolated_figures() -> None:
    freqs = np.linspace(5.0, 200.0, 391)
    w, z = 2 * math.pi * 100.0, 0.05
    s = 2j * math.pi * freqs
    psd = np.abs(w * w / (s * s + 2 * z * w * s + w * w)) ** 2 * freqs
    from types import SimpleNamespace

    rec = SimpleNamespace(
        effective_freq_hz=100.0,
        max_accel_mm_s2=31000.0,
        recommended_shaper="mzv",
        moving_mass_kg=0.9,
        compliance_share_pct={"belt": 60.0},
    )
    graph = SimpleNamespace(freqs_hz=freqs, raw_psd=psd, damping_ratio=z)
    settings = ua.UsableAccelSettings(belt_freq_map=True, map_residual_spread=0.05, bed_spread_source="fixed")
    usable = {"x": None, "y": ua.axis_usable_accel("y", rec, graph, settings)}
    assert usable["y"]["fine_detail"]["method"] == "interpolated"
    fd.run_fine_detail_paths(usable, factors=fd.PATH_FACTORS[:13])
    y = usable["y"]
    assert usable["fine_detail_method"] == "path_check"
    for block in (y, y["no_map"], y["kalico_default_spread"], y["kalico_default_spread"]["no_map"]):
        assert block["fine_detail"]["method"] == "path_check"
        assert block["gain_expected"] == pytest.approx(min(block["gain_whole_chain"], block["gain_fine_detail"]), abs=1e-3)
    assert y["fine_detail"]["worst_path"] and y["fine_detail"]["corner_gain"] >= y["fine_detail"]["gain"]


# ---------------------------------------------------------------------------------------------
# The second mode's share
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("share", [0.2, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("psd_power", [0.0, 1.0])
def test_share_is_recovered_from_two_peak_heights(share: float, psd_power: float) -> None:
    f1, z1, f2, z2 = 100.0, 0.05, 140.0, 0.04
    ratio, f_pk = sm.second_mode_peak_ratio(f1, z1, f2, z2, share, psd_power)
    assert ratio is not None and f_pk < f2
    res = sm.second_mode_share(ratio, f1, z1, f_pk, z2, psd_power)
    assert res["share"] == pytest.approx(share, rel=0.02) and not res["clipped"]
    assert res["freq"] == pytest.approx(f2, rel=0.01)
    assert res["dip"] is None if share >= 1.0 else res["dip"] == pytest.approx(f2 / math.sqrt(1.0 - share), rel=0.02)


# Kalico README_AWD.md "Height against share": second mode at 1.4x, equal damping, % of the main
# peak, (divided by frequency, not divided); None = shoulder only.
PEAK_HEIGHTS = {
    (0.15, 0.03): (3, 5),
    (0.15, 0.05): (None, None),
    (0.30, 0.03): (9, 12),
    (0.30, 0.05): (10, 14),
    (0.50, 0.05): (18, 25),
    (0.50, 0.08): (None, 30),
    (1.00, 0.05): (38, 53),
    (1.00, 0.08): (42, 56),
}


@pytest.mark.parametrize("key", list(PEAK_HEIGHTS))
def test_predicted_peak_heights_match_kalicos_table(key: tuple[float, float]) -> None:
    share, zeta = key
    for power, want in zip((1.0, 2.0), PEAK_HEIGHTS[key]):
        ratio, _ = sm.second_mode_peak_ratio(100.0, zeta, 140.0, zeta, share, power)
        if want is None:
            assert ratio is None
        else:
            assert ratio is not None and 100.0 * ratio == pytest.approx(want, abs=1.0)


def test_nozzle_second_mode_reads_the_share_of_the_nearest_mode() -> None:
    f1, z1 = 100.0, 0.05
    cands = [
        {"freq_hz": 95.0, "zeta": 0.03, "share": 0.02, "label": "below", "source": "structure"},  # below: not picked
        {"freq_hz": 125.0, "zeta": 0.03, "share": 0.005, "label": "too weak", "source": "structure"},
        {"freq_hz": 140.0, "zeta": 0.03, "share": 0.3, "label": "pitch", "source": "structure"},
        {"freq_hz": 210.0, "zeta": 0.03, "share": 0.45, "label": "whip", "source": "structure"},
        {"freq_hz": 260.0, "zeta": 0.03, "share": 0.9, "label": "beyond 2.2x", "source": "structure"},
    ]
    out = sm.nozzle_second_mode(f1, z1, cands)
    assert out["found"] and out["label"] == "pitch" and out["freq_ratio"] == pytest.approx(1.4)
    # Read from the two peak heights of the response built from every mode: near the mode's own share
    # (the modes above it take a little of the second peak)
    assert out["read_from"] == "peak_heights" and out["share"] == pytest.approx(0.3, rel=0.2)
    assert out["strongest"]["label"] == "whip"
    h = out["peak_height_pct"]
    assert h["divided"] is not None and h["not_divided"] > h["divided"]  # f^2 weights the higher peak more
    assert out["verification"] == sm.VERIFICATION_LABEL
    # Alone, the mode's share is recovered exactly
    alone = sm.nozzle_second_mode(f1, z1, [cands[2]])
    assert alone["share"] == pytest.approx(0.3, rel=0.01)
    # A mode too weak for a separate peak: the mode's own share, and the shoulder threshold
    weak = sm.nozzle_second_mode(f1, z1, [dict(cands[2], share=0.03)])
    assert weak["read_from"] == "mode" and weak["share"] == pytest.approx(0.03) and weak["shoulder_share"] > 0.03
    assert sm.nozzle_second_mode(f1, z1, cands[:2])["found"] is False


def test_share_from_a_residue_ratio_round_trips_the_two_mode_form() -> None:
    # G1 ((1 - c) + c G2) = p1 G1 + p2 G2 with p1 + p2 = 1; the residue ratio q = p2 / p1 gives c back
    for c in (-0.3, 0.1, 0.5):
        for r in (1.3, 1.8):
            p2 = -c / (r * r - 1.0)
            q = p2 / (1.0 - p2)
            assert sm.share_from_residue_ratio(q, r) == pytest.approx(c, rel=1e-9)
    # nozzle_response_sq with one mode is the two-mode gain squared
    for f in (60.0, 100.0, 150.0):
        assert sm.nozzle_response_sq(f, 100.0, 0.05, [(140.0, 0.04, 0.3)]) == pytest.approx(
            sm.two_mode_gain(f, 100.0, 0.05, 140.0, 0.04, 0.3) ** 2, rel=1e-12
        )
    assert sm.share_at(0.3, 20.0, 55.0) == pytest.approx(0.825)


# ---------------------------------------------------------------------------------------------
# On the Monolith: share by position, heat
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def monolith_report() -> dict:
    from printsim.engine import evaluate_printer
    from printsim.schema import PrinterSpec

    spec = PrinterSpec.from_yaml(Path(__file__).resolve().parents[1] / "examples" / "voron_monolith_awd.yaml")
    return evaluate_printer(spec, panel_mesh_n=2).to_dict()


def test_monolith_reports_the_nozzle_share_at_centre_and_both_x_edges(monolith_report: dict) -> None:
    positions = monolith_report["axis_modes_by_position"]["positions"]
    assert [p["position"] for p in positions] == ["centre", "x_left", "x_right"]
    for p in positions:
        for ax in ("x", "y"):
            res = p[ax]["second_mode_nozzle"]
            assert res["verification"] == sm.VERIFICATION_LABEL
            if res["found"]:
                assert 1.0 < res["freq_ratio"] <= sm.SECOND_MODE_MAX_RATIO
                assert abs(res["share"]) >= sm.SECOND_MODE_MIN_SHARE or res["read_from"] == "peak_heights"
    usable = monolith_report["kalico_usable_accel"]
    assert usable["fine_detail_method"] == "interpolated"
    for ax in ("x", "y"):
        a = usable[ax]
        assert a["gain_expected"] <= a["gain_whole_chain"] + 1e-9
        assert a["expected_set_by"] in ("whole_chain", "fine_detail", "drive")


def test_monolith_belt_heat_check_is_monotonic_and_reports_both_tension_estimates(monolith_report: dict) -> None:
    heat = monolith_report["kalico_usable_accel"]["y"]["belt_heat"]
    assert heat["verification"] == ua.VERIFICATION_LABEL and heat["set_temp_c"] == 22.0
    rows = heat["rows"]
    assert [r["temp_c"] for r in rows] == [60.0, 85.0]
    for kind in ("model", "pluck_reference"):
        t = [r[kind]["tension_n"] for r in rows]
        s = [r[kind]["freq_shift_pct"] for r in rows]
        assert heat["cold_tension_n"] < t[0] < t[1] and 0.0 < s[0] < s[1]  # hotter: tighter, higher
    # The pluck reference: tension goes as the pluck frequency squared
    assert heat["pluck_reference"]["tension_ratios"] == pytest.approx([1.0, (237 / 198) ** 2, (259 / 198) ** 2], abs=1e-3)
    # Low tension: the frequency falls faster the lower it goes
    low = {r["tension_ratio"]: r["freq_shift_pct"] for r in heat["low_tension"]}
    assert low[0.25] < low[0.5] < low[0.75] < 0.0 < low[1.5]
    assert abs(low[0.25] - low[0.5]) > abs(low[0.75])
    within = all(abs(r["model"]["freq_shift_pct"]) <= heat["map_residual_pct"] for r in rows)
    assert heat["cold_map_within_residual_hot"]["model"] is within


# ---------------------------------------------------------------------------------------------
# Cross-check against Kalico's own code, when a checkout is present
# ---------------------------------------------------------------------------------------------

KALICO_DIR = Path(os.environ.get("KALICO_DIR", Path.home() / "Projects" / "kalico"))


def _kalico_sim():
    path = KALICO_DIR / "scripts" / "sim_awd_corexy.py"
    try:
        available = path.is_file() and "def path_holds" in path.read_text(encoding="utf-8")
    except PermissionError:
        available = False
    if not available:
        pytest.skip(f"no accessible Kalico checkout with the --paths suite at {KALICO_DIR}")
    sys.path.insert(0, str(KALICO_DIR / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("kalico_sim_awd_corexy", path)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(KALICO_DIR / "scripts"))
    return mod


def _kalico_ring_analysis():
    klippy = KALICO_DIR / "klippy"
    try:
        available = (klippy / "extras" / "ring_analysis.py").is_file()
    except PermissionError:
        available = False
    if not available:
        pytest.skip(f"no accessible Kalico checkout with ring_analysis.py at {KALICO_DIR}")
    sys.path.insert(0, str(klippy))
    try:
        mod = importlib.import_module("extras.ring_analysis")
    finally:
        sys.path.remove(str(klippy))
    if not hasattr(mod, "second_mode_share"):
        pytest.skip("Kalico's ring_analysis.py has no second_mode_share yet")
    return mod


def test_cross_check_path_check_against_kalico() -> None:
    sim = _kalico_sim()
    _, _, _, sdp = sim._load_calibrator()
    f, z, a = 97.0, 0.05, 28000.0
    second = {"freq": 1.4 * f, "zeta": z, "share": 0.3, "spread": 0.03}
    cases = (
        (ua.smooth_mzv_kernel(f), sdp.get_mzv_smoother(f, z), None),
        (ua.smooth_flatness_kernel(f, z, 0.65), sdp.get_flatness_smoother(f, z, window_alpha=0.65), second),
    )
    for name, pts in fd.path_features():
        for mine, theirs, sec in cases:
            e1, t1 = fd.path_error(pts, mine, f, z, a, 300.0, (-0.05, 0.0, 0.05), sec)
            e2, t2 = sim.path_error(np, pts, theirs, f, z, a, 300.0, (-0.05, 0.0, 0.05), sec)
            assert e1 == pytest.approx(e2, abs=1e-12) and t1 == pytest.approx(t2, rel=1e-12), name
    assert [n for n, _ in fd.path_features()] == [n for n, _ in sim.path_features()]
    w1 = fd.path_kernel(fd.path_two_mode_smoother(f, z, 1.4 * f, z, 1.0))
    w2, _ = sim.path_kernel(np, sim.path_two_mode_smoother(sdp, f, z, 1.4 * f, z, 1.0))
    assert np.max(np.abs(w1 - w2)) < 1e-12


def test_cross_check_second_mode_share_against_kalico() -> None:
    ra = _kalico_ring_analysis()
    for share in (-0.3, 0.15, 0.5, 1.2):
        for power in (0.0, 1.0, 2.0):
            mine = sm.second_mode_peak_ratio(100.0, 0.05, 140.0, 0.04, share, power)
            theirs = ra.second_mode_peak_ratio(100.0, 0.05, 140.0, 0.04, share, power)
            if theirs[0] is None:
                assert mine[0] is None
                continue
            assert mine[0] == pytest.approx(theirs[0], rel=1e-9) and mine[1] == pytest.approx(theirs[1], rel=1e-9)
            got = sm.second_mode_share(theirs[0], 100.0, 0.05, theirs[1], 0.04, power, opposite=share < 0)
            want = ra.second_mode_share(theirs[0], 100.0, 0.05, theirs[1], 0.04, power, opposite=share < 0)
            assert got["share"] == pytest.approx(want["share"], rel=1e-6)
            assert got["clipped"] == want["clipped"]

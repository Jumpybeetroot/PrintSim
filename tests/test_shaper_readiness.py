"""ZV readiness (`printsim.fea.shaper_readiness.zv_readiness`) and SHAPER_CALIBRATE-exact CSV reading.

Ground truth: on one clean, narrow resonance Klipper's legacy rule keeps ZV; a second peak near twice
the main frequency (where ZV passes almost everything) or a main peak wider than the damping limit
hands it to MZV, and flattening that peak hands it back. Monotonic check: a taller 2x peak holds a
larger share of ZV's leftover vibration.
"""

from __future__ import annotations

import numpy as np
import pytest

from printsim.fea.adxl_calibration import load_shaper_fit_psd, shaper_readiness_from_csv
from printsim.fea.klipper_shaper import _mobility_psd, calibrate_axis_shapers, synthesize_axis_psd
from printsim.fea.shaper_readiness import (
    ZV_DAMPING_LIMIT_TABLE,
    find_psd_peaks,
    flatten_peak,
    zv_damping_limit,
    zv_readiness,
)


def _psd(f0=60.0, zeta=0.05, modes=()):
    return synthesize_axis_psd("x", f0, secondary_modes=modes, damping_primary=zeta)


def test_clean_narrow_peak_is_zv_ready() -> None:
    f, p = _psd()
    r = zv_readiness(f, p, firmware="klipper_legacy", main_damping_ratio=0.05, axis="X")
    assert r["status"] == "ready"
    assert r["legacy_pick"] == "ZV"
    assert r["actions"] == []
    assert r["accel_gain_pct"] > 15.0
    assert r["mzv_margin_pct"] < 0.0
    assert "recommends ZV" in r["firmware_note"]


def test_current_klipper_and_kalico_notes_say_set_zv_by_hand() -> None:
    f, p = _psd()
    for fw in ("klipper", "kalico"):
        r = zv_readiness(f, p, firmware=fw, main_damping_ratio=0.05, axis="Y")
        assert r["status"] == "ready"
        assert "shaper_type_y: zv" in r["firmware_note"]


def test_peak_near_twice_main_costs_zv_and_flattening_it_restores_zv() -> None:
    f, p = _psd(modes=((120.0, 0.6),))
    r = zv_readiness(f, p, firmware="klipper_legacy", main_damping_ratio=0.05)
    assert r["status"] != "ready"
    peak = max(r["peaks"], key=lambda d: d["zv_leftover_share_pct"])
    assert peak["kind"] == "zv_weak_band"
    assert peak["freq_ratio"] == pytest.approx(2.0, abs=0.05)
    assert peak["zv_leftover_share_pct"] > 50.0
    assert peak["zv_wins_without"] is True
    assert r["actions"][0]["target"] == "zv_weak_band"


def test_taller_2x_peak_holds_more_of_zvs_leftover() -> None:
    shares = []
    for part in (0.45, 0.6, 0.8):
        f, p = _psd(modes=((120.0, part),))
        r = zv_readiness(f, p, firmware="klipper_legacy", main_damping_ratio=0.05)
        shares.append(max(d["zv_leftover_share_pct"] for d in r["peaks"]))
    assert shares == sorted(shares) and shares[-1] > shares[0]


def test_wide_main_peak_is_blamed_on_width() -> None:
    f, p = _psd(zeta=0.12)
    r = zv_readiness(f, p, firmware="klipper_legacy", main_damping_ratio=0.12)
    assert r["status"] == "not_ready"
    assert r["main_peak"]["too_wide"] is True
    assert r["actions"][0]["target"] == "main_peak"


def test_twin_peak_is_labelled_near() -> None:
    f = np.linspace(5.0, 220.0, 216)
    p = _mobility_psd(f, 57.0, 0.04) + 0.9 * _mobility_psd(f, 66.0, 0.04)
    r = zv_readiness(f, p, firmware="klipper_legacy")
    assert r["status"] != "ready"
    assert any(d["kind"] == "near" for d in r["peaks"])


@pytest.mark.parametrize("f0", [50.0, 140.0])
def test_damping_limit_table_matches_the_fitter(f0) -> None:
    """Re-derive the table: the damping ratio where a clean peak's ZV/MZV score ratio crosses 1.2."""

    def ratio(z: float) -> float:
        f, p = synthesize_axis_psd("x", f0, damping_primary=z)
        g = calibrate_axis_shapers(
            "x", f0, freqs_hz=f, raw_psd=p, include_step_response=False, include_zv_readiness=False
        )
        c = {x.name: x for x in g.candidates}
        return c["ZV"].score / c["MZV"].score

    lo, hi = 0.03, 0.15
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ratio(mid) < 1.2 else (lo, mid)
    assert 0.5 * (lo + hi) == pytest.approx(zv_damping_limit(f0), abs=0.006)
    assert [z for _, z in ZV_DAMPING_LIMIT_TABLE] == sorted((z for _, z in ZV_DAMPING_LIMIT_TABLE), reverse=True)


def test_find_and_flatten_peaks() -> None:
    p = np.array([0.0, 1.0, 0.2, 0.6, 0.1, 0.05])
    peaks = find_psd_peaks(p, 0.05)
    assert [w[0] for w in peaks] == [1, 3]
    flat = flatten_peak(p, *peaks[1][1:])
    assert flat[3] < p[3] and flat[1] == p[1]


def _klipper_csv(freqs, psd_xyz, extra_cols: str = "") -> str:
    head = "freq,psd_x,psd_y,psd_z,psd_xyz" + extra_cols
    rows = [f"{f:.3f},{v * 0.7:.6e},{v * 0.2:.6e},{v * 0.1:.6e},{v:.6e}" + ("," + "0.5" if extra_cols else "") for f, v in zip(freqs, psd_xyz)]
    return "\n".join([head, *rows])


def test_csv_is_read_like_calibrate_shaper() -> None:
    freqs = np.arange(0.0, 201.0, 1.5259)
    raw = 1e4 * (_mobility_psd(np.maximum(freqs, 0.1), 60.0, 0.05) + 0.02) * (freqs + 0.1)
    plain = load_shaper_fit_psd(_klipper_csv(freqs, raw))
    assert plain.column == "psd_xyz" and plain.divided_by_frequency
    freqs = np.round(freqs, 3)  # as written to the CSV
    band = (freqs >= 5.0) & (freqs <= 220.0)
    expected = raw[band] / (freqs[band] + 0.1)
    low = freqs[band] < 10.0
    expected[low] *= np.exp(-((10.0 / (freqs[band][low] + 0.1)) ** 2) + 1.0)
    assert np.allclose(plain.psd, expected, rtol=1e-4)  # CSV keeps 3 decimals of frequency
    # SHAPER_CALIBRATE output already went through that step
    with_shapers = load_shaper_fit_psd(_klipper_csv(freqs, raw, extra_cols=",mzv(60.2)"))
    assert not with_shapers.divided_by_frequency
    assert np.allclose(with_shapers.psd, raw[band], rtol=1e-5)
    # Kalico rolls the low end off with tanh instead
    kal = load_shaper_fit_psd(_klipper_csv(freqs, raw), firmware="kalico")
    assert np.allclose(kal.psd, raw[band] * np.tanh(0.1 * freqs[band]) / (freqs[band] + 0.1), rtol=1e-5)


def test_readiness_from_csv_reports_firmware_pick_and_readiness() -> None:
    freqs = np.arange(0.0, 201.0, 1.5259)
    raw = 1e4 * _mobility_psd(np.maximum(freqs, 0.1), 60.0, 0.05) * (freqs + 0.1)
    out = shaper_readiness_from_csv(_klipper_csv(freqs, raw), axis="X", firmware="klipper")
    assert out["recommended_shaper"] == "MZV"
    z = out["zv_readiness"]
    assert z["status"] == "ready"
    assert z["firmware_pick"]["shaper"] == "MZV"
    legacy = shaper_readiness_from_csv(_klipper_csv(freqs, raw), axis="X", firmware="klipper_legacy")
    assert legacy["recommended_shaper"] == "ZV"


def _clean_csv() -> str:
    freqs = np.arange(0.0, 201.0, 1.5259)
    raw = 1e4 * _mobility_psd(np.maximum(freqs, 0.1), 60.0, 0.05) * (freqs + 0.1)
    return _klipper_csv(freqs, raw)


def test_readiness_over_api_mcp_and_wasm() -> None:
    import json

    from fastapi.testclient import TestClient

    from printsim.api.server import create_app
    from printsim.mcp_server import TOOLS_SCHEMA, dispatch_tool
    from printsim.wasm_dispatch import dispatch_api_request

    body = {"csv_text": _clean_csv(), "axis": "Y", "shaper_firmware": "klipper_legacy"}
    res = TestClient(create_app()).post("/api/shaper/readiness", json=body)
    assert res.status_code == 200
    assert res.json()["recommended_shaper"] == "ZV" and res.json()["zv_readiness"]["status"] == "ready"
    bad = TestClient(create_app()).post("/api/shaper/readiness", json={"csv_text": "not,a,csv"})
    assert bad.status_code == 400

    assert any(t["name"] == "shaper_zv_readiness" for t in TOOLS_SCHEMA)
    mcp = dispatch_tool("shaper_zv_readiness", body)
    assert mcp["axis"] == "Y" and mcp["zv_readiness"]["legacy_pick"] == "ZV"

    env = dispatch_api_request("POST", "/api/shaper/readiness", json.dumps(body))
    assert env["status"] == 200
    wasm = json.loads(env["body_text"])
    assert wasm["recommended_shaper"] == "ZV" and wasm["zv_readiness"]["status"] == "ready"


def test_readiness_takes_the_firmwares_max_smoothing() -> None:
    """``max_smoothing_mm`` limits the fits the same way over the function, REST, MCP and WASM."""
    import json

    from fastapi.testclient import TestClient

    from printsim.api.server import create_app
    from printsim.mcp_server import dispatch_tool
    from printsim.wasm_dispatch import dispatch_api_request

    csv_text = _clean_csv()
    plain = shaper_readiness_from_csv(csv_text, axis="X", firmware="klipper_legacy")
    limited = shaper_readiness_from_csv(csv_text, axis="X", firmware="klipper_legacy", max_smoothing_mm=0.08)
    assert "max_smoothing_mm" not in plain and limited["max_smoothing_mm"] == 0.08
    assert limited["candidates"] != plain["candidates"]
    assert limited["zv_readiness"]["status"] == plain["zv_readiness"]["status"]  # readiness judges the graph

    body = {"csv_text": csv_text, "axis": "X", "shaper_firmware": "klipper_legacy", "max_smoothing_mm": 0.08}
    client = TestClient(create_app())
    res = client.post("/api/shaper/readiness", json=body)
    assert res.status_code == 200 and res.json()["candidates"] == limited["candidates"]
    assert client.post("/api/shaper/readiness", json=dict(body, max_smoothing_mm=0.01)).status_code == 422
    assert dispatch_tool("shaper_zv_readiness", body)["candidates"] == limited["candidates"]
    env = dispatch_api_request("POST", "/api/shaper/readiness", json.dumps(body))
    assert env["status"] == 200 and json.loads(env["body_text"])["candidates"] == limited["candidates"]
    bad = dispatch_api_request("POST", "/api/shaper/readiness", json.dumps(dict(body, max_smoothing_mm=0.01)))
    assert bad["status"] == 400

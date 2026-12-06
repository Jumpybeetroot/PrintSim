"""Regression tests for backend, API, and solver performance optimizations.

Verifies exact numerical parity and caching/lazy-loading contracts without altering physics results.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from printsim.api.server import create_app
from printsim.cad_assets.registry import (
    clear_asset_cache,
    list_hardware_assets,
    load_superelement,
)
from printsim.fea.klipper_shaper import (
    DEFAULT_SHAPER_DAMPING_RATIO,
    TEST_DAMPING_RATIOS,
    _fit_single_shaper,
    get_shaper_pulses,
    resolve_shaper_ei_defs,
)
from printsim.schema.printdb_bridge import (
    clear_printdb_cache,
    get_record_specs,
    get_reference_constant,
    is_printdb_available,
)
from printsim.schema.printer import PrinterSpec
from printsim.thermal.hotend import simulate_hotend_thermal
from printsim.thermal.pressure_advance import (
    _outflow_and_slope_from_table,
    build_extrusion_pressure_model,
)


def test_printdb_reference_lookup_cached() -> None:
    clear_printdb_cache()
    val1 = get_reference_constant("references/does-not-exist", "missing_key", 12.5)
    val2 = get_reference_constant("references/does-not-exist", "missing_key", 12.5)
    assert val1 == pytest.approx(12.5)
    assert val2 == pytest.approx(12.5)
    if is_printdb_available():
        s1 = get_record_specs("components/motors/ldo-42sth48-2504ac", si=False)
        s2 = get_record_specs("components/motors/ldo-42sth48-2504ac", si=False)
        assert s1 == s2
        # Mutating returned dict must not poison the cache.
        assert s1 is not None
        s1["__sentinel__"] = 1
        s3 = get_record_specs("components/motors/ldo-42sth48-2504ac", si=False)
        assert s3 is not None and "__sentinel__" not in s3


def test_extrusion_pressure_model_bisect_matches_numpy_table() -> None:
    spec = PrinterSpec.from_yaml("examples/ldo_voron_24_revd_300.yaml")
    thermal = simulate_hotend_thermal(spec, filament_id="pla")
    model = build_extrusion_pressure_model(spec, thermal)
    assert model is not None

    max_u = float(model.force_table_n[-1]) * model.compliance_m_per_n
    test_us = [-1e-4, 0.0, 1e-8, 0.05 * max_u, 0.35 * max_u, 0.72 * max_u, max_u, 1.5 * max_u]
    for u in test_us:
        v_fast, sl_fast = model.outflow_and_slope(u)
        v_ref, sl_ref = _outflow_and_slope_from_table(
            u,
            model.compliance_m_per_n,
            model.speed_table_m_s,
            model.force_table_n,
            model.force_slopes_n_s_per_m,
        )
        assert v_fast == pytest.approx(v_ref, rel=1e-12, abs=1e-15)
        assert sl_fast == pytest.approx(sl_ref, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("shaper_name", ["ZV", "MZV", "ZVD", "EI", "2HUMP_EI", "3HUMP_EI", "SMOOTH_ZV"])
@pytest.mark.parametrize("ei_defs_arg", ["closed_form", None])
def test_klipper_shaper_horner_matches_direct_pulse_sum(
    shaper_name: str, ei_defs_arg: str | None
) -> None:
    freqs = np.linspace(5.0, 200.0, 196, dtype=float)
    psd = 100.0 * np.exp(-0.5 * ((freqs - 58.0) / 4.5) ** 2) + 25.0 * np.exp(
        -0.5 * ((freqs - 95.0) / 7.0) ** 2
    )
    cand_freqs = np.arange(20.0, 140.5, 2.0, dtype=float)
    cand = _fit_single_shaper(
        shaper_name,
        freqs,
        psd,
        cand_freqs,
        vibr_threshold=0.5,
        all_vibrations=float(np.sum(psd)),
        scv=5.0,
        damping_ratio=DEFAULT_SHAPER_DAMPING_RATIO,
        shaper_ei_defs=ei_defs_arg,
    )
    resolved_ei_defs = resolve_shaper_ei_defs(ei_defs_arg, "klipper")
    amps, times = get_shaper_pulses(
        shaper_name,
        cand.freq_hz,
        damping_ratio=DEFAULT_SHAPER_DAMPING_RATIO,
        ei_defs=resolved_ei_defs,
    )
    w = amps / np.sum(amps)
    dt_tail = times[-1] - times
    omega = 2.0 * np.pi * freqs
    drs = np.asarray(TEST_DAMPING_RATIOS, dtype=float)
    d_mat = drs[:, None] * omega[None, :]
    wd_mat = np.sqrt(1.0 - drs[:, None] ** 2) * omega[None, :]
    decay = w[None, None, :] * np.exp(-d_mat[:, :, None] * dt_tail[None, None, :])
    phase = wd_mat[:, :, None] * times[None, None, :]
    ref_vals = np.max(
        np.sqrt(np.sum(decay * np.sin(phase), axis=2) ** 2 + np.sum(decay * np.cos(phase), axis=2) ** 2),
        axis=0,
    )
    np.testing.assert_allclose(cand.attenuation_curve, ref_vals, rtol=1e-12, atol=1e-12)


def test_subpart_recovery_vectorized_and_shared_arrays() -> None:
    asset = load_superelement("toolheads", "stealthburner")
    if asset is None or asset.subpart_recovery is None:
        pytest.skip("Baked stealthburner superelement not present")
    rec = asset.subpart_recovery
    rec_same = rec.scaled(1.0, 1.0)
    assert rec_same is rec
    rec_scaled = rec.scaled(1.25, 0.85)
    assert rec_scaled.field_points_m is rec.field_points_m
    assert rec_scaled.field_disp_op is rec.field_disp_op

    q = np.linspace(-1e-4, 2e-4, 12, dtype=np.float64)
    subparts = rec_scaled.recover(q)
    assert len(subparts) == len(rec_scaled.names)
    assert all(sp["strain_energy_j"] >= 0.0 and sp["local_flex_um"] >= 0.0 for sp in subparts)
    field = rec_scaled.recover_field(q)
    assert field is not None
    assert len(field["flex_um"]) == len(field["points_mm"])


def test_api_gzip_slim_hardware_and_cached_endpoints() -> None:
    clear_asset_cache()
    slim = list_hardware_assets(include_explicit_joint_report=False)
    full = list_hardware_assets(include_explicit_joint_report=True)
    if slim.get("gantry_brackets"):
        sample_id = next(iter(slim["gantry_brackets"]))
        assert "explicit_joint_report" not in slim["gantry_brackets"][sample_id]
        assert sample_id in full["gantry_brackets"]

    app = create_app()
    client = TestClient(app)

    r_cat = client.get("/api/catalog", headers={"Accept-Encoding": "gzip"})
    assert r_cat.status_code == 200
    assert r_cat.headers.get("content-encoding") == "gzip"

    r_hw = client.get("/api/assets/hardware", headers={"Accept-Encoding": "gzip"})
    assert r_hw.status_code == 200
    assert r_hw.headers.get("content-encoding") == "gzip"
    hw_data = r_hw.json()
    for entry in hw_data.get("gantry_brackets", {}).values():
        assert "explicit_joint_report" not in entry

    spec = PrinterSpec.from_yaml("examples/ldo_voron_24_revd_300.yaml")
    body = {"spec": spec.model_dump(mode="json"), "record_studio_session": False}
    r1 = client.post("/api/simulate", json=body, headers={"Accept-Encoding": "gzip"})
    r2 = client.post("/api/simulate", json=body, headers={"Accept-Encoding": "gzip"})
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.headers.get("content-encoding") == "gzip"
    assert r1.content == r2.content


def test_api_session_import_does_not_eagerly_import_fastapi_server() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, printsim.api.session; "
                "assert 'printsim.api.server' not in sys.modules, 'server imported eagerly'; "
                "assert 'fastapi' not in sys.modules, 'fastapi imported eagerly'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

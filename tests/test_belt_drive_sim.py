"""Closed-form and sanity checks for the CoreXY belt path and the time-domain belt drive simulator."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from printsim.fea.belt_drive_sim import (
    BeltSimOptions,
    _TensionLaw,
    build_belt_drive_model,
    run_belt_scenario,
    simulate_belt_drive,
    span_flap_frequencies_hz,
)
from printsim.fea.modal import _solve_coupled_drive_2dof
from printsim.gcode.trajectory import (
    Trajectory,
    corner_trajectory,
    line_trajectory,
    plan_moves,
    sample_trajectory,
)
from printsim.geometry import build_assembly
from printsim.geometry.belt_path import (
    corexy_belt_layout,
    evaluate_chain,
    loop_length_variation_mm,
)
from printsim.schema import PrinterSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _asm(name: str = "corexy_voron_style.yaml"):
    return build_assembly(PrinterSpec.from_yaml(EXAMPLES / name))


def _rest(model, duration_s: float = 0.2, dt: float = 5e-5) -> Trajectory:
    n = int(round(duration_s / dt)) + 1
    t = np.arange(n) * dt
    start = np.array(model.ref_bed_xy_m)
    return Trajectory(t, np.tile(start, (n, 1)), np.zeros((n, 2)), np.zeros((n, 2)), label="rest")


def _peak_freq_hz(sig: np.ndarray, dt: float) -> float:
    s = (sig - np.mean(sig)) * np.hanning(sig.size)
    n = 32 * sig.size
    spec = np.abs(np.fft.rfft(s, n=n))
    f = np.fft.rfftfreq(n, dt)
    spec[f < 2.0] = 0.0
    return float(f[int(np.argmax(spec))])


# ---------------------------------------------------------------------------
# Belt path geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["corexy_voron_style.yaml", "voron_monolith_awd.yaml", "vzbot_330_awd.yaml"]
)
def test_tangent_points_touch_their_pulleys(name: str) -> None:
    lay = corexy_belt_layout(_asm(name))
    for ch in lay.chains:
        geo = evaluate_chain(ch, 0.013, -0.021)
        for s in range(ch.n_spans):
            for end, pi in ((geo.span_start_m[s], s), (geo.span_end_m[s], s + 1)):
                p = ch.pulleys[pi]
                radial = end - geo.centers_m[pi]
                assert abs(float(np.linalg.norm(radial)) - p.radius_m) < 1e-9
                if p.radius_m > 0.0:
                    assert abs(float(np.dot(radial, geo.span_dir[s]))) < 1e-9


@pytest.mark.parametrize("name", ["corexy_voron_style.yaml", "voron_monolith_awd.yaml"])
def test_ideal_corexy_loop_length_is_constant_across_the_bed(name: str) -> None:
    var = loop_length_variation_mm(_asm(name))
    assert var
    for v in var.values():
        assert v["spread_mm"] < 1e-6


# ---------------------------------------------------------------------------
# Span flapping (Galerkin moving string)
# ---------------------------------------------------------------------------


def test_string_modes_match_closed_form_with_bending() -> None:
    t, mu, ell, ei = 20.0, 0.0083, 0.35, 1.15e-5
    f = span_flap_frequencies_hz(t, mu, ell, ei, 0.0, 6)
    for n in range(1, 7):
        exact = (n / (2.0 * ell)) * math.sqrt(t / mu) * math.sqrt(1.0 + (ei / t) * (n * math.pi / ell) ** 2)
        assert f[n - 1] == pytest.approx(exact, rel=5e-3)


def test_moving_string_fundamental_matches_wickert_mote() -> None:
    # Wickert & Mote (1990): f1 = (1 / 2L) c (1 - v^2 / c^2) for a string moving at v.
    t, mu, ell = 20.0, 0.0083, 0.35
    c = math.sqrt(t / mu)
    v = 0.5 * c
    f = span_flap_frequencies_hz(t, mu, ell, 0.0, v, 16)
    exact = (1.0 / (2.0 * ell)) * c * (1.0 - v * v / (c * c))
    assert f[0] == pytest.approx(exact, rel=1e-2)


def test_flap_frequency_rises_with_tension_and_falls_with_span() -> None:
    lo = span_flap_frequencies_hz(10.0, 0.0083, 0.3, 1e-5, 0.0, 1)[0]
    hi = span_flap_frequencies_hz(40.0, 0.0083, 0.3, 1e-5, 0.0, 1)[0]
    long = span_flap_frequencies_hz(10.0, 0.0083, 0.6, 1e-5, 0.0, 1)[0]
    assert hi > lo > long


# ---------------------------------------------------------------------------
# Tension law
# ---------------------------------------------------------------------------


def test_belt_cannot_push() -> None:
    law = _TensionLaw(lambda _t: 20000.0, 10.0, linear=False)
    t = law.solve(np.array([-1e-4, 0.0, 1e-4]), np.full(3, 0.4), np.full(3, 1e-6))
    assert t[0] == 0.0 and t[1] == 0.0
    assert t[2] == pytest.approx(1e-4 / (0.4 / 20000.0 + 1e-6), rel=1e-6)


# ---------------------------------------------------------------------------
# Drive model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["corexy_voron_style.yaml", "voron_monolith_awd.yaml"])
@pytest.mark.parametrize("lumped", [False, True])
def test_static_stiffness_matches_drive_stiffness_model(name: str, lumped: bool) -> None:
    asm = _asm(name)
    mdl = build_belt_drive_model(asm, BeltSimOptions(lumped=lumped))
    k_x = mdl.static_axis_stiffness_n_m(mdl.meta["j0"], "x")
    assert k_x == pytest.approx(mdl.meta["k_belt_subsystem_n_m"], rel=1e-2)


def test_locked_motor_free_vibration_matches_spring_mass_and_conserves_energy() -> None:
    asm = _asm()
    opt = BeltSimOptions(
        lumped=True, linear_ea=True, damping=False, rail_friction=False, idler_friction=False,
        lock_motors=True, initial_carriage_offset_m=(5e-6, 0.0), n_record=4000,
    )
    mdl = build_belt_drive_model(asm, opt)
    res = simulate_belt_drive(asm, _rest(mdl, 0.3), opt, model=mdl)
    e = res.error_m[:, 0]
    dt = float(res.t_s[1] - res.t_s[0])
    k_x = mdl.static_axis_stiffness_n_m(mdl.meta["j0"], "x")
    f_exact = math.sqrt(k_x / mdl.mass_matrix[0, 0]) / (2.0 * math.pi)
    assert _peak_freq_hz(e, dt) == pytest.approx(f_exact, rel=5e-3)
    n5 = e.size // 5
    assert np.max(np.abs(e[-n5:])) == pytest.approx(np.max(np.abs(e[:n5])), rel=2e-3)


def test_free_motor_vibration_matches_two_dof_drive_closed_form() -> None:
    asm = _asm()
    opt = BeltSimOptions(
        lumped=True, linear_ea=True, damping=False, rail_friction=False, idler_friction=False,
        initial_carriage_offset_m=(5e-6, 0.0), n_record=4000,
    )
    mdl = build_belt_drive_model(asm, opt)
    res = simulate_belt_drive(asm, _rest(mdl, 0.4), opt, model=mdl)
    r = float(mdl.rot_radius[mdl.drive_rot_idx[0]])
    n_mot = len(mdl.drive_rot_idx)
    k_motor = n_mot * float(mdl.rot_k_theta[mdl.drive_rot_idx[0]]) / r**2
    m_rot = n_mot * float(mdl.rot_inertia[mdl.drive_rot_idx[0]]) / r**2
    k_x = mdl.static_axis_stiffness_n_m(mdl.meta["j0"], "x")
    sol = _solve_coupled_drive_2dof(k_x, k_motor, 1e15, mdl.mass_matrix[0, 0], m_rot)
    f_exact = math.sqrt(sol["w1_sq"]) / (2.0 * math.pi)
    dt = float(res.t_s[1] - res.t_s[0])
    assert _peak_freq_hz(res.error_m[:, 0], dt) == pytest.approx(f_exact, rel=1e-2)


def test_machine_at_rest_stays_at_rest_under_pretension() -> None:
    asm = _asm()
    opt = BeltSimOptions(transverse_seed_m=0.0, n_record=200)
    mdl = build_belt_drive_model(asm, opt)
    res = simulate_belt_drive(asm, _rest(mdl, 0.05), opt, model=mdl)
    assert np.max(np.abs(res.error_m)) < 1e-9
    assert np.max(np.abs(res.tension_n - mdl.t0_n)) < 1e-6
    assert np.max(np.abs(res.flap_mid_m)) < 1e-12


def test_seeded_span_rings_at_its_string_frequency() -> None:
    asm = _asm()
    opt = BeltSimOptions(damping=False, rail_friction=False, idler_friction=False, transverse_seed_m=1e-5, n_record=4000)
    mdl = build_belt_drive_model(asm, opt)
    res = simulate_belt_drive(asm, _rest(mdl, 0.4), opt, model=mdl)
    s = int(np.argmax(res.span_length_m * (res.span_mode_count > 0)))
    expected = span_flap_frequencies_hz(mdl.t0_n, mdl.mu_kg_m, float(res.span_length_m[s]), mdl.ei_nm2, 0.0, 1)[0]
    dt = float(res.t_s[1] - res.t_s[0])
    assert _peak_freq_hz(res.flap_mid_m[:, s], dt) == pytest.approx(expected, rel=2e-2)


def test_motor_commands_follow_corexy_kinematics() -> None:
    asm = _asm()
    spec = asm.spec
    opt = BeltSimOptions(lumped=True, rail_friction=False)
    mdl = build_belt_drive_model(asm, opt)
    cx, cy = mdl.ref_bed_xy_m[0] * 1e3, mdl.ref_bed_xy_m[1] * 1e3
    r = float(mdl.rot_radius[mdl.drive_rot_idx[0]])
    deltas = {}
    for axis in ("x", "y"):
        tr = line_trajectory(spec.kinematics, (cx, cy), length_mm=20.0, axis=axis, speed_mm_s=20.0, accel_mm_s2=500.0)
        res = simulate_belt_drive(asm, tr, opt, model=mdl)
        d = res.motor_angle_rad[-1] - res.motor_angle_rad[0]
        assert np.allclose(np.abs(d), 0.020 / r, rtol=2e-3)
        deltas[axis] = d
        # 0.5 m/s^2 on ~1 kg through ~40-90 N/mm of belt and motor: a few um of lag.
        assert np.max(np.linalg.norm(res.error_m, axis=1)) < 3e-5
    # CoreXY: both motors turn for X and for Y, in the same sense for one and opposite for the other.
    assert np.sign(deltas["x"][0] * deltas["x"][1]) == -np.sign(deltas["y"][0] * deltas["y"][1])


def test_low_pretension_hard_corner_goes_slack_but_never_pushes() -> None:
    asm = _asm()
    opt = BeltSimOptions(pretension_n=1.0, flapping=False)
    mdl = build_belt_drive_model(asm, opt)
    cx, cy = mdl.ref_bed_xy_m[0] * 1e3, mdl.ref_bed_xy_m[1] * 1e3
    tr = corner_trajectory(asm.spec.kinematics, (cx - 20.0, cy - 20.0), accel_mm_s2=20000.0)
    res = simulate_belt_drive(asm, tr, opt, model=mdl)
    assert np.min(res.tension_n) >= 0.0
    assert np.any(res.tension_n == 0.0)


def test_heavier_toolhead_rings_more_after_a_corner() -> None:
    peaks = []
    for scale in (1.0, 2.0):
        asm = _asm()
        asm.x_moving_mass_kg *= scale
        asm.y_moving_mass_kg *= scale
        opt = BeltSimOptions(lumped=True)
        mdl = build_belt_drive_model(asm, opt)
        cx, cy = mdl.ref_bed_xy_m[0] * 1e3, mdl.ref_bed_xy_m[1] * 1e3
        tr = corner_trajectory(asm.spec.kinematics, (cx - 20.0, cy - 20.0))
        res = simulate_belt_drive(asm, tr, opt, model=mdl)
        peaks.append(float(np.max(np.linalg.norm(res.error_m, axis=1))))
    assert peaks[1] > peaks[0]


def test_run_belt_scenario_reports_full_and_lumped() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml")
    out = run_belt_scenario(spec, "corner", include_series=False, include_frames=False)
    assert out["full"]["mode"] == "full" and out["lumped"]["mode"] == "lumped"
    assert len(out["full"]["spans"]) == len(out["spans"]) > len(out["lumped"]["spans"]) - 1
    assert out["full"]["nozzle_error_peak_um"] > 0.0
    with pytest.raises(ValueError):
        run_belt_scenario(PrinterSpec.from_yaml(EXAMPLES / "cartesian_bedslinger.yaml"), "corner")


def test_input_shaper_uses_the_ei_definition_the_firmware_builds() -> None:
    from printsim.fea.klipper_shaper import resolve_shaper_ei_defs
    from printsim.gcode.trajectory import apply_input_shaper

    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    traj = corner_trajectory(spec.kinematics, (150.0, 150.0))
    closed = apply_input_shaper(traj, "ei", 60.0, ei_defs="closed_form")
    poly = apply_input_shaper(traj, "ei", 60.0, ei_defs="polynomial")
    assert np.max(np.abs(closed.pos_m - poly.pos_m)) > 1e-9

    out = run_belt_scenario(
        spec, "corner", shaper="ei", shaper_freq_hz=60.0, compare_lumped=False,
        include_series=False, include_frames=False,
    )
    kin = spec.kinematics
    assert out["trajectory"]["shaper_ei_defs"] == resolve_shaper_ei_defs(
        kin.shaper_ei_defs, kin.shaper_firmware
    )


# ---------------------------------------------------------------------------
# Motion sampler
# ---------------------------------------------------------------------------


def test_plan_moves_corner_junction_is_square_corner_velocity() -> None:
    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    tr = corner_trajectory(spec.kinematics, (100.0, 100.0))
    assert tr.pos_m[-1] == pytest.approx([0.14, 0.14], abs=1e-9)
    from printsim.gcode.trajectory import _moves_from_points

    plan = plan_moves(_moves_from_points([(0, 0), (40, 0), (40, 40)], 300.0, None), spec.kinematics)
    assert plan.junction_v_mm_s[1] == pytest.approx(spec.kinematics.square_corner_velocity_mm_s, rel=1e-9)
    samp = sample_trajectory(plan, 5e-5, settle_s=0.0)
    integ = samp.pos_m[0] + np.cumsum(samp.vel_m_s, axis=0) * 5e-5
    assert np.max(np.abs(integ - samp.pos_m)) < 2e-5


def test_cutoff_during_motion_omits_ringing_from_both_belt_models(monkeypatch) -> None:
    from functools import partial
    from printsim.gcode import trajectory

    cap = 0.012345  # between ticks of the default 50 µs sample grid
    monkeypatch.setattr(trajectory, "gcode_trajectory", partial(trajectory.gcode_trajectory, max_duration_s=cap))
    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    result = run_belt_scenario(
        spec, "gcode", gcode_text="G92 X150 Y150\nG1 X160 F6000",
        fast_preview=True, include_series=False, include_frames=False, shaper="ZV", shaper_freq_hz=50.0,
    )
    assert result["trajectory"]["duration_ms"] == pytest.approx(cap * 1e3, abs=0.005)
    assert result["trajectory"]["move_end_ms"] is None
    for model in ("full", "lumped"):
        assert result[model]["nozzle_error_peak_during_move_um"] > 0.0
        assert result[model]["ringing_peak_after_move_um"] is None
        assert result[model]["ringing_rms_after_move_um"] is None
    assert result["comparison"]["ringing_rms_delta_um"] is None


# ---------------------------------------------------------------------------
# API and agent tool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "corexy_voron_style.yaml",
        "voron_trident_300.yaml",
        "voron_monolith_awd.yaml",
        "siboor_voron_trident_awd_300.yaml",
        "vzbot_330_awd.yaml",
        "monolith_zero_m0.yaml",
    ],
)
def test_full_closed_corexy_loops_both_2wd_and_awd(name: str) -> None:
    """Both 2WD and AWD close Belt A and Belt B clamp-to-clamp with symmetric loop lengths."""
    asm = _asm(name)
    lay = corexy_belt_layout(asm)
    assert [ch.chain_id for ch in lay.chains] == ["A", "B"]
    assert all(not ch.terminal_drive for ch in lay.chains)
    lengths = [evaluate_chain(ch).path_length_m for ch in lay.chains]
    assert lengths[0] == pytest.approx(lengths[1], rel=1e-6)

    if asm.spec.gantry.drive_mode == "awd":
        for ch, ret_id in zip(lay.chains, ("A_ret", "B_ret")):
            assert ret_id in ch.span_branch_ids
            drive_pulleys = [p for p in ch.pulleys if p.role == "drive"]
            assert len(drive_pulleys) == 2
            # Return corner idler sits between the two corner drives
            assert any(p.role == "corner_idler" for p in ch.pulleys)
            geo = evaluate_chain(ch)
            # Front AWD motor wraps ~153 deg (VzBot), ~172 deg (Siboor), ~180 deg (procedural), ~218 deg (Monolith S-wrap)
            front_idx = next(i for i, p in enumerate(ch.pulleys) if p.role == "drive" and p.station in ("fl", "fr"))
            wrap_deg = math.degrees(float(geo.wrap_rad[front_idx]))
            assert 145.0 <= wrap_deg <= 230.0


def test_awd_return_span_couples_front_and_rear_motors() -> None:
    """Closed AWD belt loops balance pretension physically (zero synthetic back-tension) and couple motors."""
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml")
    asm = build_assembly(spec, toolhead_rel_pos=(0.25, 0.75, 0.5))
    opt = BeltSimOptions(n_record=400, n_frames=20)
    mdl = build_belt_drive_model(asm, opt)
    assert np.all(mdl.rot_back_tension == 0.0)
    assert len(mdl.drive_rot_idx) == 4
    ret_idx = [s for s, b in enumerate(mdl.span_branch) if b.endswith("_ret")]
    assert len(ret_idx) >= 4  # rear return + outer Y return (+ S-wrap guide spans) on A and B

    cx, cy = mdl.ref_bed_xy_m[0] * 1e3, mdl.ref_bed_xy_m[1] * 1e3
    tr = corner_trajectory(spec.kinematics, (cx - 15.0, cy - 15.0), leg_mm=30.0)
    res = simulate_belt_drive(asm, tr, opt, model=mdl)
    # Off-center carriage creates asymmetric active-branch stiffness -> real return-span tension coupling
    ret_swings = [float(np.max(res.tension_n[:, s]) - np.min(res.tension_n[:, s])) for s in ret_idx]
    assert max(ret_swings) > 0.05


def test_modal_belt_span_modes_match_closed_form_string_beam() -> None:
    """ModalResult.belt_span_modes matches exact Euler-Bernoulli tensioned string-beam harmonics."""
    from printsim.fea.components import belt_flexural_rigidity_nm2, belt_tangent_ea_fn, operating_belt
    from printsim.fea.modal import solve_modal_fea
    from printsim.geometry.belt_path import belt_paths_to_dict
    from printsim.schema.overrides import resolve_belt

    for name in ("voron_monolith_awd.yaml", "voron_trident_300.yaml"):
        spec = PrinterSpec.from_yaml(EXAMPLES / name)
        asm = build_assembly(spec)
        modal = solve_modal_fea(asm)
        bsm = modal.belt_span_modes
        assert bsm is not None
        bp = belt_paths_to_dict(corexy_belt_layout(asm))
        n_bp_spans = sum(len(c["spans"]) for c in bp["chains"])
        assert len(bsm["spans"]) == n_bp_spans
        assert modal.modes and len(modal.modes[0].span_modes) == n_bp_spans

        belt = operating_belt(spec)
        belt_cfg = resolve_belt(spec)
        t0 = float(belt.pretension_n)
        mu = float(belt_cfg["linear_mass_kg_m"])
        ei = float(belt_flexural_rigidity_nm2(belt, chamber_temp_c=float(spec.frame.chamber_temp_c)))
        ea = float(belt_tangent_ea_fn(belt, float(belt_cfg["stiffness_ea_n"]), float(spec.frame.chamber_temp_c))(t0))

        for sp in bsm["spans"]:
            ell = float(sp["length_mm"]) * 1e-3
            for n in range(1, 5):
                expected = (n / (2.0 * ell)) * math.sqrt(t0 / mu + ((math.pi * n) ** 2 * ei) / (ell * ell * mu))
                assert sp["transverse_freqs_hz"][n - 1] == pytest.approx(expected, rel=1e-3)
            expected_ax1 = (1.0 / (2.0 * ell)) * math.sqrt(ea / mu)
            assert sp["first_axial_freq_hz"] == pytest.approx(expected_ax1, rel=2e-3)

        # Serialized payload exposes both belt_span_modes and per-mode span_modes
        payload = modal.to_dict()
        assert payload["belt_span_modes"]["lowest_span_freq_hz"] > 10.0
        assert len(payload["modes"][0]["span_modes"]) == n_bp_spans

    # Non-CoreXY returns None cleanly
    bed_spec = PrinterSpec.from_yaml(EXAMPLES / "cartesian_bedslinger.yaml")
    bed_modal = solve_modal_fea(build_assembly(bed_spec))
    assert bed_modal.belt_span_modes is None


def test_belt_sim_api_and_mcp_tool() -> None:
    from fastapi.testclient import TestClient

    from printsim.api.server import app
    from printsim.mcp_server import dispatch_tool

    yaml_text = (EXAMPLES / "voron_monolith_awd.yaml").read_text(encoding="utf-8")
    out = dispatch_tool("belt_sim", {"yaml_text": yaml_text, "scenario": "corner"})
    assert out["full"]["spans"] and out["lumped"]["spans"]
    assert "layout" not in out and "frames" not in out

    client = TestClient(app)
    bad = client.post(
        "/api/belt-sim",
        json={"yaml_text": (EXAMPLES / "cartesian_bedslinger.yaml").read_text(encoding="utf-8")},
    )
    assert bad.status_code == 422
    assert client.post("/api/belt-sim", json={}).status_code == 422

    # Fast preview & explicit flap parameters pass through POST /api/belt-sim
    ok = client.post(
        "/api/belt-sim",
        json={
            "yaml_text": yaml_text,
            "scenario": "corner",
            "fast_preview": True,
            "max_flap_modes": 2,
            "flap_cutoff_hz": 650.0,
            "compare_lumped": False,
            "include_series": False,
            "include_frames": False,
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["fast_preview"] is True
    assert max(sp["flap_shapes"] for sp in body["spans"]) <= 2
    assert "lumped" not in body

    # Chromium Private Network Access (PNA) preflight OPTIONS check
    preflight = client.options(
        "/api/belt-sim",
        headers={
            "Origin": "https://jumpybeetroot.github.io",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-private-network") == "true"


def test_belt_sim_fast_preview_speedup_and_accuracy() -> None:
    """fast_preview=True runs meaningfully faster while preserving primary flapping & tension dynamics."""
    spec = PrinterSpec.from_yaml(EXAMPLES / "voron_monolith_awd.yaml")
    full_out = run_belt_scenario(
        spec, "corner", compare_lumped=False, include_series=True, include_frames=True, fast_preview=False
    )
    fast_out = run_belt_scenario(
        spec, "corner", compare_lumped=False, include_series=True, include_frames=True, fast_preview=True
    )

    assert fast_out["fast_preview"] is True
    assert full_out["fast_preview"] is False
    # Fast preview uses lighter resolution & mode caps
    assert max(sp["flap_shapes"] for sp in fast_out["spans"]) <= 3
    assert len(fast_out["frames"]["t_ms"]) <= 121
    assert len(fast_out["full_series"]["t_ms"]) <= 801
    # Speedup: at least 1.5x faster than full (typically ~2.2x)
    assert fast_out["runtime_s"]["full"] < full_out["runtime_s"]["full"] / 1.5

    # Primary dynamics remain tightly consistent
    ff = full_out["full"]
    fp = fast_out["full"]
    assert fp["nozzle_error_peak_um"] == pytest.approx(ff["nozzle_error_peak_um"], rel=0.05)
    assert fp["ringing_rms_after_move_um"] == pytest.approx(ff["ringing_rms_after_move_um"], rel=0.08)
    assert fp["min_span_tension_n"] == pytest.approx(ff["min_span_tension_n"], rel=0.05)
    assert fp["max_span_tension_n"] == pytest.approx(ff["max_span_tension_n"], rel=0.05)

    top_full = max(ff["spans"], key=lambda s: s["flap_peak_um"])
    top_fast = next(s for s in fp["spans"] if s["label"] == top_full["label"])
    assert top_fast["flap_peak_um"] == pytest.approx(top_full["flap_peak_um"], rel=0.08)
    assert top_fast["flap_main_freq_hz"] == pytest.approx(top_full["flap_main_freq_hz"], rel=0.05)


def test_belt_sim_progress_callbacks() -> None:
    """Both simulate_belt_drive and run_belt_scenario emit monotonic progress callbacks."""
    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    events_scen: list[tuple[int, int, str]] = []
    run_belt_scenario(
        spec,
        "corner",
        fast_preview=True,
        compare_lumped=True,
        include_series=False,
        include_frames=False,
        progress_cb=lambda cur, tot, msg: events_scen.append((cur, tot, msg)),
    )
    assert len(events_scen) >= 4
    assert events_scen[0][0] == 0
    assert events_scen[-1][0] == events_scen[-1][1] == 100
    assert all(a[0] <= b[0] for a, b in zip(events_scen, events_scen[1:]))

    asm = build_assembly(spec)
    opt = BeltSimOptions(fast_preview=True, max_flap_modes=2, n_frames=20, n_record=100)
    mdl = build_belt_drive_model(asm, opt)
    events_sim: list[tuple[int, int, str]] = []
    res = simulate_belt_drive(
        asm,
        _rest(mdl, 0.05),
        opt,
        model=mdl,
        progress_cb=lambda cur, tot, msg: events_sim.append((cur, tot, msg)),
    )
    assert len(events_sim) >= 2
    assert events_sim[0][0] == 0
    assert events_sim[-1][0] == events_sim[-1][1] == res.n_steps
    assert all(a[0] <= b[0] for a, b in zip(events_sim, events_sim[1:]))


def test_solver_progress_callbacks_and_pareto_batch_helpers() -> None:
    """Long-running solvers emit monotonic progress_cb hooks and Pareto batch helpers round-trip cleanly."""
    from printsim.engine.evaluator import verify_printer_deep
    from printsim.engine.optimizer import optimize_design
    from printsim.engine.pareto import (
        evaluate_pareto_batch,
        evolve_pareto_offspring,
        finalize_pareto_from_evaluations,
        generate_pareto_seed_genes,
        optimize_pareto_front,
    )
    from printsim.engine.signoff import run_signoff_verification
    from printsim.fea.adxl_calibration import fit_printer_to_adxl

    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")

    # 1. Pareto progress_cb + batch worker-pool helpers
    pareto_events: list[tuple[int, int, str]] = []
    res_p = optimize_pareto_front(
        spec,
        population_size=4,
        generations=2,
        seed=7,
        progress_cb=lambda cur, tot, msg: pareto_events.append((cur, tot, msg)),
    )
    assert res_p.pareto_front
    assert len(pareto_events) >= 2
    assert pareto_events[-1][0] == pareto_events[-1][1] == 2
    assert all(a[0] <= b[0] for a, b in zip(pareto_events, pareto_events[1:]))

    seed_genes = generate_pareto_seed_genes(spec, population_size=4, seed=7)
    assert len(seed_genes) == 4
    batch_events: list[tuple[int, int, str]] = []
    evals_g1 = evaluate_pareto_batch(
        spec,
        seed_genes,
        filament_id="pla",
        progress_cb=lambda cur, tot, msg: batch_events.append((cur, tot, msg)),
    )
    assert len(evals_g1) == 4
    assert batch_events[-1][0] == batch_events[-1][1] == 4
    offspring_g2 = evolve_pareto_offspring(spec, evals_g1, population_size=4, seed=7, generation=1)
    assert len(offspring_g2) == 4
    evals_g2 = evaluate_pareto_batch(spec, offspring_g2, filament_id="pla")
    final_batch = finalize_pareto_from_evaluations(
        spec,
        evals_g1 + evals_g2,
        population_size=4,
        generations=2,
        filament_id="pla",
    )
    assert final_batch.pareto_front
    assert final_batch.evaluations >= 2

    # 2. Optimizer progress_cb
    opt_events: list[tuple[int, int, str]] = []
    optimize_design(
        spec,
        iterations=2,
        seed=7,
        progress_cb=lambda cur, tot, msg: opt_events.append((cur, tot, msg)),
    )
    assert [e[0] for e in opt_events] == [0, 1, 2]
    assert all(e[1] == 2 for e in opt_events)

    # 3. Deep verify & Sign-Off progress_cb
    deep_events: list[tuple[int, int, str]] = []
    verify_printer_deep(
        spec,
        deep_mesh_n=4,
        deep_bed_mesh_n=8,
        progress_cb=lambda cur, tot, msg: deep_events.append((cur, tot, msg)),
    )
    assert [e[0] for e in deep_events] == [0, 1, 2]

    signoff_events: list[tuple[int, int, str]] = []
    run_signoff_verification(
        spec,
        deep_mesh_n=4,
        deep_bed_mesh_n=8,
        workspace_grid_n=2,
        include_z_extremes=False,
        max_uncertainty_groups=1,
        progress_cb=lambda cur, tot, msg: signoff_events.append((cur, tot, msg)),
    )
    assert len(signoff_events) >= 5
    assert signoff_events[0][0] == 0
    assert signoff_events[-1][0] == signoff_events[-1][1] == 100
    assert all(a[0] <= b[0] for a, b in zip(signoff_events, signoff_events[1:]))

    # 4. ADXL calibration fit_printer_to_adxl progress_cb
    freqs = np.linspace(5.0, 180.0, 90)
    psd_x = 1e3 / ((freqs - 58.0) ** 2 + 16.0)
    csv_x = "freq,psd_x\n" + "\n".join(f"{f:.2f},{p:.6f}" for f, p in zip(freqs, psd_x))
    adxl_events: list[tuple[int, int, str]] = []
    fit_printer_to_adxl(
        spec,
        axis_x_csv=csv_x,
        progress_cb=lambda cur, tot, msg: adxl_events.append((cur, tot, msg)),
    )
    assert len(adxl_events) >= 3
    assert adxl_events[0][0] == 0
    assert adxl_events[-1][0] == adxl_events[-1][1]
    assert all(a[0] <= b[0] for a, b in zip(adxl_events, adxl_events[1:]))

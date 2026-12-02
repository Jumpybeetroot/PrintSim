"""Physics & integration tests for the Box Cartesian (RenoCart-Gantry) stand-in architecture."""

from __future__ import annotations

from pathlib import Path

import pytest

from printsim.engine import evaluate_printer
from printsim.engine.invariants import check_physics_invariants
from printsim.geometry.bom import generate_bom
from printsim.geometry.builder import build_assembly
from printsim.kinematics.solvers import (
    compute_drive_stiffness_details_n_per_m,
    forward_kinematics,
    inverse_kinematics,
)
from printsim.schema import PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_box_cart() -> PrinterSpec:
    return PrinterSpec.from_yaml(EXAMPLES_DIR / "box_cartesian_renocart.yaml")


def test_box_cartesian_fk_ik_roundtrip() -> None:
    spec = _load_box_cart()
    for pt in ((0.0, 0.0, 0.0), (175.0, 175.0, 100.0), (345.0, 12.5, 290.0)):
        act = inverse_kinematics(spec, pt)
        assert act == pytest.approx(pt)
        back = forward_kinematics(spec, act)
        assert back == pytest.approx(pt)


def test_box_cartesian_independent_x_and_y_motor_mass() -> None:
    spec_awd = _load_box_cart()
    spec_2wd = spec_awd.model_copy(
        update={"gantry": spec_awd.gantry.model_copy(update={"drive_mode": "2wd"})}
    )
    spec_heavy_y_mot = spec_awd.model_copy(
        update={
            "kinematics": spec_awd.kinematics.model_copy(
                update={
                    "y_stepper": spec_awd.kinematics.effective_y_stepper.model_copy(
                        update={"motor_mass_g": 700.0}
                    )
                }
            )
        }
    )
    spec_light_x_mot = spec_awd.model_copy(
        update={
            "kinematics": spec_awd.kinematics.model_copy(
                update={
                    "xy_stepper": spec_awd.kinematics.xy_stepper.model_copy(
                        update={"motor_mass_g": 160.0}
                    )
                }
            )
        }
    )

    asm_awd = build_assembly(spec_awd)
    asm_2wd = build_assembly(spec_2wd)
    asm_heavy_y = build_assembly(spec_heavy_y_mot)
    asm_light_x = build_assembly(spec_light_x_mot)

    m_x_mot_kg = spec_awd.kinematics.effective_x_stepper.motor_mass_g * 1e-3
    # AWD BoxCart carries 2 X motors on the gantry; 2WD carries 1.
    assert asm_awd.y_moving_mass_kg - asm_2wd.y_moving_mass_kg == pytest.approx(m_x_mot_kg, abs=1e-4)
    # Heavier stationary Y motors on the frame add 0 g to moving Y mass.
    assert asm_heavy_y.y_moving_mass_kg == pytest.approx(asm_awd.y_moving_mass_kg, abs=1e-6)
    # Lighter riding X motors reduce Y moving mass by 2 * (m_x_base - 160 g) in AWD.
    expected_delta_kg = 2.0 * (spec_awd.kinematics.effective_x_stepper.motor_mass_g - 160.0) * 1e-3
    assert asm_awd.y_moving_mass_kg - asm_light_x.y_moving_mass_kg == pytest.approx(
        expected_delta_kg, abs=1e-4
    )
    # X moving mass is unaffected by motor swaps.
    assert asm_awd.x_moving_mass_kg == pytest.approx(asm_light_x.x_moving_mass_kg, abs=1e-6)


def test_box_cartesian_independent_x_and_y_belts() -> None:
    spec_base = _load_box_cart()
    spec_y_9mm = spec_base.model_copy(
        update={
            "gantry": spec_base.gantry.model_copy(
                update={"y_belt": spec_base.gantry.belt.model_copy()}
            )
        }
    )
    spec_y_12mm_steel = spec_base.model_copy(
        update={
            "gantry": spec_base.gantry.model_copy(
                update={
                    "y_belt": spec_base.gantry.belt.model_copy(
                        update={"type": "gt2_12mm", "core": "steel", "pretension_n": 95.0}
                    )
                }
            )
        }
    )

    asm_9 = build_assembly(spec_y_9mm)
    asm_12s = build_assembly(spec_y_12mm_steel)

    det_x_9 = compute_drive_stiffness_details_n_per_m(asm_9, "X")
    det_x_12s = compute_drive_stiffness_details_n_per_m(asm_12s, "X")
    det_y_9 = compute_drive_stiffness_details_n_per_m(asm_9, "Y")
    det_y_12s = compute_drive_stiffness_details_n_per_m(asm_12s, "Y")

    # Changing y_belt must leave X cord stiffness unchanged while stiffening Y substantially.
    assert float(det_x_12s["k_belt_cord_n_m"]) == pytest.approx(float(det_x_9["k_belt_cord_n_m"]), rel=1e-6)
    assert float(det_y_12s["k_belt_cord_n_m"]) > float(det_y_9["k_belt_cord_n_m"]) * 1.5


def test_box_cartesian_evaluate_bom_and_invariants() -> None:
    spec = _load_box_cart()
    report = evaluate_printer(spec)
    assert report.spec.architecture == "box_cartesian"
    assert report.kinematics.xy_motor_count == 6
    assert report.kinematics.belt_bend_fatigue_risk is False
    assert report.modal_fea.shaper_x is not None
    assert report.modal_fea.shaper_y is not None
    assert report.modal_fea.shaper_x.effective_freq_hz > 70.0
    assert report.modal_fea.shaper_y.effective_freq_hz > 55.0

    bom = generate_bom(spec)
    assert bom.architecture == "box_cartesian"
    assert bom.total_cost_usd > 0.0

    inv = check_physics_invariants(spec, "box_cartesian_renocart")
    failures = [c for c in inv if c.status == "fail"]
    assert not failures, f"Box Cartesian physics invariants failed: {failures}"


def test_motor_recommender_weights_and_axis_ranking() -> None:
    import json

    from printsim.engine.motor_recommender import recommend_best_motors
    from printsim.schema import STEPPER_CATALOG
    from printsim.wasm_dispatch import dispatch_api_request

    for pid, meta in STEPPER_CATALOG.items():
        assert float(meta["motor_mass_g"]) > 50.0, f"Missing/invalid mass for {pid}"

    spec = _load_box_cart()
    rec_x = recommend_best_motors(spec, axis="x")
    assert rec_x["total_catalog_motors"] == len(STEPPER_CATALOG)
    assert len(rec_x["candidates"]) == len(STEPPER_CATALOG)
    assert rec_x["candidates"][0]["badge"] == "Best Overall"
    assert rec_x["candidates"][0]["motor_mass_g"] <= 240.0

    rec_y = recommend_best_motors(spec, axis="y")
    assert all(abs(c["y_mass_delta_g"]) < 1e-6 for c in rec_y["candidates"])

    # Verify Pyodide WASM dispatch route
    raw = dispatch_api_request(
        "POST",
        "/api/recommend/motors",
        json.dumps({"spec": spec.model_dump(mode="json"), "axis": "x", "top_n": 5}),
    )
    payload = raw if isinstance(raw, dict) else json.loads(raw)
    assert payload["status"] == 200
    body = json.loads(payload["body_text"]) if isinstance(payload.get("body_text"), str) else payload["body"]
    assert len(body["candidates"]) == 5


def test_drivetrain_recommender_all_four_dimensions() -> None:
    from printsim.engine.motor_recommender import recommend_best_motors

    spec = _load_box_cart()
    res = recommend_best_motors(
        spec,
        search_x_motor=True,
        search_y_motor=True,
        search_x_pulley=True,
        search_y_pulley=True,
        top_n=10,
    )
    assert res["searched"]["x_motor"] is True
    assert res["searched"]["y_motor"] is True
    assert res["searched"]["x_pulley"] is True
    assert res["searched"]["y_pulley"] is True
    assert res["search_space_size"] > 10_000
    assert len(res["candidates"]) == 10
    top = res["candidates"][0]
    assert top["badge"] == "Best Overall"
    assert 16 <= top["x_pulley_teeth"] <= 36
    assert 16 <= top["y_pulley_teeth"] <= 36
    assert top["usable_accel_mm_s2"] > 20_000.0


def test_box_cartesian_tubular_linear_motor_modes() -> None:
    spec_belt = _load_box_cart()
    spec_hybrid_y = spec_belt.model_copy(
        update={"gantry": spec_belt.gantry.model_copy(update={"y_drive_kind": "linear_motor"})}
    )
    spec_full_lin = spec_belt.model_copy(
        update={
            "gantry": spec_belt.gantry.model_copy(
                update={"x_drive_kind": "linear_motor", "y_drive_kind": "linear_motor"}
            )
        }
    )

    asm_belt = build_assembly(spec_belt)
    asm_hyb = build_assembly(spec_hybrid_y)
    asm_lin = build_assembly(spec_full_lin)

    # Hybrid Linear Y adds 2 * 380 g movers to Y moving mass without changing X moving mass.
    assert asm_hyb.x_moving_mass_kg == pytest.approx(asm_belt.x_moving_mass_kg, abs=1e-6)
    assert asm_hyb.y_moving_mass_kg - asm_belt.y_moving_mass_kg == pytest.approx(0.76, abs=1e-4)
    # Full Linear adds 380 g mover on X.
    assert asm_lin.x_moving_mass_kg - asm_belt.x_moving_mass_kg == pytest.approx(0.38, abs=1e-4)

    # Linear motor axis has zero belt moving mass and >> belted drive stiffness.
    det_y_belt = compute_drive_stiffness_details_n_per_m(asm_belt, "Y")
    det_y_lin = compute_drive_stiffness_details_n_per_m(asm_hyb, "Y")
    assert float(det_y_lin["belt_moving_mass_kg"]) == 0.0
    assert float(det_y_lin["k_drive_n_m"]) > float(det_y_belt["k_drive_n_m"])

    # Full evaluate_printer passes cleanly for both Hybrid and Full Linear.
    rep_hyb = evaluate_printer(spec_hybrid_y)
    rep_lin = evaluate_printer(spec_full_lin)
    assert rep_hyb.modal_fea.shaper_y is not None
    assert rep_lin.modal_fea.shaper_x is not None
    assert rep_hyb.modal_fea.shaper_y.effective_freq_hz > 90.0
    assert rep_lin.modal_fea.shaper_x.effective_freq_hz > 100.0

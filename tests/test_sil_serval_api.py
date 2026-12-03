"""Tests for the POST /api/sil/serval FastAPI endpoint."""

from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient

from printsim.api.server import app

client = TestClient(app)


def _build_smooth_csv(
    *,
    duration_s: float = 0.20,
    n_samples: int = 500,
    x0: float = 140.0,
    y0: float = 140.0,
    dx: float = 20.0,
    dy: float = 10.0,
    include_e: bool = True,
) -> str:
    """Build a C2-smooth minimum-jerk sampled CSV trajectory."""
    header = "t_s,x_mm,y_mm,e_mm" if include_e else "t_s,x_mm,y_mm"
    lines = [header]
    for i in range(n_samples):
        u = i / max(n_samples - 1, 1)
        t = u * duration_s
        # Quintic minimum-jerk s(u) = 10 u^3 - 15 u^4 + 6 u^5
        s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        x = x0 + dx * s
        y = y0 + dy * (0.5 * (1.0 - math.cos(math.pi * s)))
        if include_e:
            e = 0.04 * math.hypot(dx, dy) * s
            lines.append(f"{t:.6f},{x:.6f},{y:.6f},{e:.6f}")
        else:
            lines.append(f"{t:.6f},{x:.6f},{y:.6f}")
    return "\n".join(lines) + "\n"


def _build_piecewise_cubic_json() -> dict:
    """Build a valid C1-continuous piecewise-cubic polynomial JSON payload."""
    # Two 0.1 s segments moving smoothly in X from 140 -> 150 -> 160 mm,
    # and in Y from 140 -> 140 -> 150 mm.
    dt = 0.10
    # Segment 1 (x): 140 -> 150, v(0)=0, v(dt)=150 => c0=140, c1=0, c2=1500, c3=-5000
    # Check: x(dt) = 140 + 1500*0.01 - 5000*0.001 = 150; v(dt) = 300 - 150 = 150
    # Segment 2 (x): 150 -> 160, v(0)=150, v(dt)=0 => c0=150, c1=150, c2=0, c3=-5000
    # Check: x(dt) = 150 + 15 - 5 = 160; v(dt) = 150 - 150 = 0
    return {
        "name": "inline_cubic_corner",
        "claimed_corner_dev_um": 50.0,
        "reference_xy_mm": [[140.0, 140.0], [150.0, 140.0], [160.0, 150.0]],
        "axes": {
            "x": [
                {"t0_s": 0.0, "dt_s": dt, "c0": 140.0, "c1": 0.0, "c2": 1500.0, "c3": -5000.0},
                {"t0_s": dt, "dt_s": dt, "c0": 150.0, "c1": 150.0, "c2": 0.0, "c3": -5000.0},
            ],
            "y": [
                {"t0_s": 0.0, "dt_s": dt, "c0": 140.0, "c1": 0.0, "c2": 0.0, "c3": 0.0},
                {"t0_s": dt, "dt_s": dt, "c0": 140.0, "c1": 0.0, "c2": 3000.0, "c3": -20000.0},
            ],
            "e": [
                {"t0_s": 0.0, "dt_s": dt, "c0": 0.0, "c1": 4.0, "c2": 0.0, "c3": 0.0},
                {"t0_s": dt, "dt_s": dt, "c0": 0.4, "c1": 4.0, "c2": 0.0, "c3": 0.0},
            ],
        },
    }


def test_serval_api_default_clothoid_open_loop_and_foc() -> None:
    """Default built-in clothoid evaluation works for both drive modes with <= 400 XY overlay points."""
    for drive_type in ("open_loop_stepper", "foc_closed_loop"):
        resp = client.post(
            "/api/sil/serval",
            json={"drive_type": drive_type},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["mode"] == "evaluate"
        assert "evaluation" in data
        ev = data["evaluation"]
        assert ev["drive_mode"] == drive_type
        assert "corner_audit" in ev
        assert "mode_inverse_stress" in ev
        assert "follower_pa" in ev

        overlay = data["xy_overlay"]
        assert "reference_xy_mm" in overlay
        assert "candidate_xy_mm" in overlay
        assert 0 < len(overlay["reference_xy_mm"]) <= 400
        assert 0 < len(overlay["candidate_xy_mm"]) <= 400
        assert len(overlay["candidate_xy_mm"][0]) == 2


def test_serval_api_inline_trajectory_json_and_csv_with_bowden() -> None:
    """Inline piecewise-cubic JSON and sampled CSV with bowden_length_mm=500.0 succeed."""
    cubic_payload = _build_piecewise_cubic_json()
    resp_json = client.post(
        "/api/sil/serval",
        json={
            "trajectory_json": cubic_payload,
            "bowden_length_mm": 500.0,
            "drive_type": "open_loop_stepper",
        },
    )
    assert resp_json.status_code == 200, resp_json.text
    d_json = resp_json.json()
    assert d_json["mode"] == "evaluate"
    assert d_json["evaluation"]["trajectory_name"] == "inline_cubic_corner"
    assert "follower_pa" in d_json["evaluation"]
    assert 0 < len(d_json["xy_overlay"]["candidate_xy_mm"]) <= 400

    csv_text = _build_smooth_csv(duration_s=0.18, n_samples=600)
    resp_csv = client.post(
        "/api/sil/serval",
        json={
            "trajectory_csv": csv_text,
            "bowden_length_mm": 500.0,
            "drive_type": "foc_closed_loop",
        },
    )
    assert resp_csv.status_code == 200, resp_csv.text
    d_csv = resp_csv.json()
    assert d_csv["mode"] == "evaluate"
    assert d_csv["evaluation"]["drive_mode"] == "foc_closed_loop"
    assert 0 < len(d_csv["xy_overlay"]["candidate_xy_mm"]) <= 400
    assert 0 < len(d_csv["xy_overlay"]["reference_xy_mm"]) <= 400


def test_serval_api_ab_compare_csv() -> None:
    """A/B comparison mode returns mode='compare', pareto_verdict, and baseline+candidate overlays."""
    baseline_csv = _build_smooth_csv(duration_s=0.25, n_samples=600, dx=20.0, dy=15.0)
    candidate_csv = _build_smooth_csv(duration_s=0.18, n_samples=600, dx=20.0, dy=15.0)

    resp = client.post(
        "/api/sil/serval",
        json={
            "baseline_csv": baseline_csv,
            "trajectory_csv": candidate_csv,
            "drive_type": "open_loop_stepper",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["mode"] == "compare"
    assert "diff" in data
    # Candidate is 70 ms faster than baseline with identical path endpoints
    assert data["diff"]["delta_duration_ms"] < -50.0
    assert data["diff"]["pareto_verdict"] in {"pareto_dominant", "pareto_tradeoff"}

    overlay = data["xy_overlay"]
    assert "reference_xy_mm" in overlay
    assert "baseline_xy_mm" in overlay
    assert "candidate_xy_mm" in overlay
    assert 0 < len(overlay["baseline_xy_mm"]) <= 400
    assert 0 < len(overlay["candidate_xy_mm"]) <= 400


def test_serval_api_invalid_drive_type_rejected() -> None:
    """Invalid drive_type returns HTTP 400 or 422."""
    resp = client.post(
        "/api/sil/serval",
        json={"drive_type": "invalid_magic_drive"},
    )
    assert resp.status_code in (400, 422)


def test_serval_api_inline_spec_yaml_and_missing_spec_path() -> None:
    """Inline spec_yaml works and missing spec_path returns HTTP 400."""
    spec_text = Path("examples/voron_monolith_awd.yaml").read_text(encoding="utf-8")
    csv_text = _build_smooth_csv(duration_s=0.12, n_samples=200)
    resp_ok = client.post(
        "/api/sil/serval",
        json={
            "spec_yaml": spec_text,
            "trajectory_csv": csv_text,
            "drive_type": "foc_closed_loop",
        },
    )
    assert resp_ok.status_code == 200, resp_ok.text
    assert resp_ok.json()["mode"] == "evaluate"

    resp_missing = client.post(
        "/api/sil/serval",
        json={"spec_path": "examples/does_not_exist_999.yaml"},
    )
    assert resp_missing.status_code == 400


def test_serval_api_rejects_local_file_path_leak(tmp_path: Path) -> None:
    """Posting a local file path as trajectory_csv, baseline_csv, or spec_path must not leak its contents."""
    secret_file = tmp_path / ".env"
    secret_file.write_text("SECRET_KEY=12345\n", encoding="utf-8")

    # 1. trajectory_csv pointing to a local secret file
    resp_traj = client.post(
        "/api/sil/serval",
        json={"trajectory_csv": str(secret_file)},
    )
    assert 400 <= resp_traj.status_code < 500
    assert "SECRET_KEY" not in resp_traj.text
    assert "12345" not in resp_traj.text

    # 2. baseline_csv pointing to a local secret file
    resp_base = client.post(
        "/api/sil/serval",
        json={"baseline_csv": str(secret_file)},
    )
    assert 400 <= resp_base.status_code < 500
    assert "SECRET_KEY" not in resp_base.text
    assert "12345" not in resp_base.text

    # 3. spec_path pointing outside workspace to a local secret file
    resp_spec = client.post(
        "/api/sil/serval",
        json={"spec_path": str(secret_file)},
    )
    assert 400 <= resp_spec.status_code < 500
    assert "SECRET_KEY" not in resp_spec.text
    assert "12345" not in resp_spec.text

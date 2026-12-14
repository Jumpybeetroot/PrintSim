"""Cash required to upgrade an existing build and supported paired gains."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import printsim.engine.upgrade_optimizer as optimizer
from printsim.api.server import create_app
from printsim.geometry.bom import BOMLineItem, generate_bom
from printsim.schema import PrinterSpec
from printsim.wasm_dispatch import dispatch_api_request

PRESET = Path(__file__).parents[1] / "examples/ldo_voron_trident_revd_300.yaml"
PATH = "/api/upgrades/optimize"
ACCEL = "achievable_max_accel_mm_s2"
FLEX = "combined_max_deflection_um"


def _line(sku, cost, qty=1):
    return BOMLineItem(
        sku=sku, name=sku, category="frame", specification="20 mm", quantity=qty,
        unit="pcs", unit_cost_usd=cost, total_cost_usd=cost * qty, total_mass_g=1,
    )


def _bom(*items):
    return SimpleNamespace(items=items)


def test_price_new_inventory_without_refunds_or_assuming_unpriced_parts_are_free():
    cut = _line("FRM-CUT-01", 98)
    bracket = _line("GNT-BKT-ABS-PRINTED", 28)
    existing = _bom(cut, bracket, _line("fastener", 0.04, 50), _line("old", 310))
    bought = optimizer.purchase_list(
        existing,
        _bom(replace(cut, sku="FRM-CUT-03"), bracket, _line("fastener", 0.04, 60), _line("new", 110)),
        new_gantry=True,
    )
    assert [(item["sku"], item["quantity"], item["cost_usd"]) for item in bought] == [
        ("GNT-BKT-ABS-PRINTED", 1, 28), ("fastener", 10, 0.40), ("new", 1, 110),
    ]
    longer = _bom(replace(cut, specification="22 mm"))
    assert optimizer.purchase_list(existing, longer, new_gantry=False)[0]["cost_usd"] == 98
    unpriced = replace(cut, total_cost_usd=None, price_basis="unpriced")
    assert optimizer.purchase_list(_bom(), _bom(unpriced), new_gantry=False) is None
    assert optimizer.purchase_list(_bom(unpriced), _bom(unpriced), new_gantry=False) == []


def test_stock_trident_real_package_and_bom():
    spec = PrinterSpec.from_yaml(PRESET)
    packages = optimizer._packages(spec)
    replacement = spec.model_copy(deep=True)
    packages["Printed Monolith 2WD gantry kit"](replacement)
    assert replacement.gantry.belt_routing == "monolith_short"
    assert "Printed Monolith 2WD gantry kit" not in optimizer._packages(replacement)
    purchases = optimizer.purchase_list(generate_bom(spec), generate_bom(replacement), new_gantry=True)
    assert {"GNT-BKT-ABS-PRINTED", "MOT-BELT-XY", "MOT-IDLER", "MOT-PULLEY-DRV"} <= {
        p["sku"] for p in purchases
    }
    assert "MOT-Y-RAIL" not in {p["sku"] for p in purchases}
    assert sum(p["cost_usd"] for p in purchases) == pytest.approx(152.13)
    spec.gantry.drive_mode = "awd"
    assert "Printed Monolith 2WD gantry kit" not in optimizer._packages(spec)
    spec.frame.profile = "extrusion_3030"
    assert not optimizer._packages(spec)


def test_rail_and_door_matching_preserves_material_and_dimensions():
    rail = replace(_line("MOT-Y-RAIL", 16.8), specification="Steel, L=400 mm, bottom-face mount")
    door = replace(_line("ENC-DOOR", 30), specification="PC, 3.0 mm, Clip-In Enclosure / Hinged Door, 460x500 mm")
    remount = replace(rail, specification="Steel, L=400 mm, inner-side mount")
    reused = replace(door, specification="PC, 3.0 mm, Hinged Viewing Door (Bolted Structural), 460x500 mm")
    assert optimizer.purchase_list(_bom(rail, door), _bom(remount, reused), new_gantry=True) == []
    longer = replace(remount, specification="Steel, L=410 mm, inner-side mount")
    thicker = replace(reused, specification="PC, 4.0 mm, Hinged Viewing Door (Bolted Structural), 460x500 mm")
    assert len(optimizer.purchase_list(_bom(rail, door), _bom(longer, thicker), new_gantry=True)) == 2
    acrylic = replace(reused, specification="Acrylic, 3.0 mm, Hinged Viewing Door (Bolted Structural), 460x500 mm")
    assert optimizer.purchase_list(_bom(door), _bom(acrylic), new_gantry=True)[0]["sku"] == "ENC-DOOR"


def test_160_dollar_search_includes_monolith_with_reused_rails(monkeypatch):
    # Exercise real package qualification, BOMs and feasibility. Stub only the costly paired draws.
    monkeypatch.setattr(optimizer, "compare_designs_with_uncertainty", lambda *args, **kw: {
        "verdict": "indistinguishable", "metrics": {ACCEL: {"lower": -1, "upper": 1}}
    })
    result = optimizer.optimize_upgrades(optimizer.UpgradeOptimizerRequest(
        spec=PrinterSpec.from_yaml(PRESET), budget_usd=160,
    ))
    assert any(row["changes"] == ["Printed Monolith 2WD gantry kit"] and row["spend_usd"] == 152.13
               for row in result["shortlisted"])


@pytest.mark.parametrize("value", [-1, 12.001, 1e99, float("nan"), True, "200"])
def test_invalid_budgets(value):
    with pytest.raises(ValidationError):
        optimizer.UpgradeOptimizerRequest(spec=PrinterSpec(), budget_usd=value)


def test_zero_budget_http_and_wasm_agree_and_do_not_try_paired_solver():
    client = TestClient(create_app())
    body = {"spec": PrinterSpec.from_yaml(PRESET).model_dump(mode="json"), "budget_usd": 0}
    http = client.post(PATH, json=body)
    wasm = dispatch_api_request("POST", PATH, json.dumps(body))
    assert http.status_code == wasm["status"] == 200
    result = http.json()
    assert result == json.loads(wasm["body_text"])
    assert result["keep_current"] and not result["shortlisted"]
    assert result["screened"] == 15 and result["exclusions"] == {"over_budget": 15}
    assert result["baseline"] > 0
    body["budget_usd"] = -1
    assert client.post(PATH, json=body).status_code == 422
    assert dispatch_api_request("POST", PATH, json.dumps(body))["status"] == 422


@pytest.mark.parametrize("goal", [ACCEL, FLEX])
def test_paired_bounds_reverse_nominal_order_and_respect_budget(monkeypatch, goal):
    # Synthetic gains let us test ranking independently from calibration drift.
    base = PrinterSpec.from_yaml(PRESET)
    unchanged = base.model_dump()
    packages = {
        "A": lambda spec: setattr(spec, "description", spec.description + "A"),
        "B": lambda spec: setattr(spec, "description", spec.description + "B"),
    }

    def key(spec):
        return spec.description[len(base.description):]

    monkeypatch.setattr(optimizer, "_packages", lambda _base: packages)
    monkeypatch.setattr(optimizer, "generate_bom", lambda spec: _bom(*[
        _line(name, {"A": 10, "B": 20.01}[name]) for name in key(spec)
    ]))
    monkeypatch.setattr(optimizer, "_feasible", lambda *_: True)
    monkeypatch.setattr(optimizer, "evaluate_printer", lambda spec, **kw: spec)
    def metrics(spec):
        delta = {"": 0, "A": 2, "B": 1, "AB": 3}[key(spec)]
        return {ACCEL: 20 + delta, FLEX: 20 - delta}

    monkeypatch.setattr(optimizer, "_extract_core_metrics", metrics)
    checked = []

    def paired(current, spec, **settings):
        checked.append(key(spec))
        assert settings["position_ref"] == "nozzle"
        assert settings["toolhead_rel_pos"] == (0.1, 0.3, 0.7)
        assert settings["filament_id"] == "abs"
        lower = {"AB": 0.1, "A": 0.5, "B": 0.9}[key(spec)]
        lo, hi = (lower, 2) if goal == ACCEL else (-2, -lower)
        return {"verdict": "supported_gain", "metrics": {goal: {"lower": lo, "upper": hi}}}

    monkeypatch.setattr(optimizer, "compare_designs_with_uncertainty", paired)
    req = optimizer.UpgradeOptimizerRequest(
        spec=base, primary_metric=goal, budget_usd=30.01,
        filament_id="abs", toolhead_rel_pos=(0.1, 0.3, 0.7),
    )
    result = optimizer.optimize_upgrades(req)
    assert result["screened"] == result["nominal_gains"] == 3
    assert checked == ["AB", "A", "B"]
    best, second, third = result["shortlisted"]
    assert best["changes"] == ["B"] and second["changes"] == ["A"] and third["changes"] == ["A", "B"]
    assert best["conservative_gain"] == 0.9 and not result["keep_current"]
    assert third["spend_usd"] == 30.01
    assert PrinterSpec.model_validate(third["spec"]).description == base.description + "AB"
    assert base.model_dump() == unchanged

    checked.clear()
    quick = optimizer.optimize_upgrades(req.model_copy(update={"quick": True}))
    assert quick["quick"] and quick["feasible"] == 3
    assert checked == ["AB", "A"]
    assert quick["shortlisted"][0]["changes"] == ["A"]

    checked.clear()
    cheaper = optimizer.optimize_upgrades(req.model_copy(update={"budget_usd": 30.0}))
    assert cheaper["exclusions"]["over_budget"] == 1
    assert checked == ["A", "B"]
    monkeypatch.setattr(optimizer, "compare_designs_with_uncertainty", lambda *args, **kw: {
        "verdict": "indistinguishable", "metrics": {goal: {"lower": -1, "upper": 1}}
    })
    unclear = optimizer.optimize_upgrades(req)
    assert unclear["keep_current"] and all(not row["supported"] for row in unclear["shortlisted"])
    monkeypatch.setattr(optimizer, "_feasible", lambda *_: False)
    unsafe = optimizer.optimize_upgrades(req)
    assert unsafe["keep_current"] and unsafe["exclusions"] == {"infeasible": 3}

# Upgrade optimizer

In **Guided → Compare parts** (**Simulate & Compare** → **Upgrade optimizer**), enter the maximum you can spend in USD (default $200). Pick a goal and select **Find upgrades**. The current build is the $0 alternative. The pinned comparison build stays untouched.

- **Raise acceleration** compares achievable acceleration in mm/s², including shaper, motor and belt limits.
- **Raise lower X/Y resonance** compares the lower of the two predicted axis frequencies in Hz.
- **Reduce combined deflection** compares maximum combined deflection in µm, including gravity. A negative change favors the upgrade.

**Full** checks uncertainty for every viable combination. **Quick** checks up to two combinations with the highest nominal improvement. A quick result can miss a better-supported option. Full searches can take several minutes in a browser. Cancel from the panel or the Studio job control.

The panel shows the two highest-ranked results first. Expand the list for the other results. Open **Review parts and changes** to inspect quantities, price sources and settings. **Apply to current build** is available only for supported improvements. It applies the complete candidate specification as a normal Studio edit, which you can undo. Editing the build, simulation conditions, budget, goal or search mode clears the prior ranking.

## Search space

The initial catalog covers CoreXY builds with 2020 frame profiles. The solver enumerates all nonempty subsets of the compatible packages, up to 15 combinations. It uses the same beam options, panel definitions and coupled gantry settings as the existing design tools.

| Package | Eligibility |
|---|---|
| CNC corner gussets | No existing frame bracing |
| 3 mm bolted aluminum 5052 panels | Open frame or clipped enclosure, without custom panel overrides |
| Carbonara 20 × 20 mm X beam with two-wall clamped inserts | 2020 extrusion X beam and a single X rail |
| Printed Monolith 2WD gantry | Stock printed Voron or LDO kit with stock CoreXY routing, 6 mm GT2 belts, kit XY joints, 2WD, 2020 extrusion X beam and a single X rail |

The engine validates each edited specification and screens for clearance, available motion, thermal flow and achievable acceleration. It checks belt overtension, shaft bending, step skipping and belt slip at achievable acceleration. Unsupported builds have no eligible packages. Switch off diagnostic subsystem isolation before searching.

## Spending and uncertainty

The engine compares the hardware BOMs at a common neutral pose. It matches stock by part, specification and unit, allowing for renumbered frame cuts. An unchanged rail can move to another mounting face. A hinged door can stay when its material, thickness and dimensions match the replacement enclosure. Only the extra quantity incurs a purchase.

A replacement incurs its full new cost, with zero credit for removed hardware. The printed Monolith package requires new brackets and changes the drive from 6 mm to 9 mm belts, including matched idlers and drive pulleys. A new unpriced line excludes the combination. Included items add no separate cost. Each purchase rounds to cents before the budget check.

Prices come from the active BOM catalog and can include estimates. Check supplier quotes, physical fit, machining, fasteners, taxes, shipping and labor before buying. The optimizer cannot verify a complete installation or guarantee a measured performance gain.

For every selected candidate, the paired solver uses 12 shared-condition samples at the same filament, toolhead position and panel mesh as the baseline. The displayed 90% interval estimates **candidate minus current** with model discrepancy enabled. Historical coverage varies by machine. The conservative gain is the lower interval endpoint for acceleration or frequency and the negative upper endpoint for deflection. A recommendation requires both a positive conservative gain and a `supported_gain` verdict from the paired solver. Supported options rank first, then by larger conservative gain, then lower spend. The solver compares each upgrade against the current build. The ranking alone cannot establish a meaningful difference between two candidates.

## API

Native Studio and the Pages worker both accept `POST /api/upgrades/optimize`. This example uses a complete preset and a full search.

```python
import httpx

server = "http://127.0.0.1:8000"
preset = httpx.get(f"{server}/api/presets/ldo_voron_trident_revd_300").json()
response = httpx.post(f"{server}/api/upgrades/optimize", timeout=600, json={
    "spec": preset["spec"],
    "budget_usd": 200,
    "primary_metric": "achievable_max_accel_mm_s2",
    "quick": False,
    "filament_id": "pla",
    "toolhead_rel_pos": [0.5, 0.5, 0.5],
    "position_ref": "nozzle",
    "panel_mesh_n": 3,
})
response.raise_for_status()
result = response.json()
if result["keep_current"]:
    print("Keep the current build")
else:
    best = result["shortlisted"][0]
    print(best["changes"], best["spend_usd"], best["conservative_gain"])
```

Only `spec` and `budget_usd` are required. The other defaults are shown above. The alternative metric IDs are `min_axis_hz` and `combined_max_deflection_um`. The budget accepts nonnegative whole cents in dollars. The request also accepts a gantry position reference.

The response includes the baseline value, eligible packages, screened and feasible counts, exclusion counts, nominal improvements and the assessed `shortlisted` rows. Each row contains its full `spec`, `changes`, itemized `purchases`, `spend_usd`, paired `metric`, `conservative_gain` and `supported` flag. Compare the length of `shortlisted` with `feasible` to identify partial coverage.

## Example result

With the settings above, the LDO Trident Rev D 300 simulation gave a 5,400 mm/s² baseline. Of 15 combinations, eight exceeded the budget and seven received paired checks. Three showed a supported gain in this run.

| Upgrade | Estimated purchases | Modeled 90% interval for acceleration gain |
|---|---:|---:|
| Carbonara beam with inserts + printed Monolith 2WD | $191.90 | +3,011 to +7,187 mm/s² |
| CNC gussets + printed Monolith 2WD | $184.13 | +2,331 to +5,930 mm/s² |
| Printed Monolith 2WD | $152.13 | +2,241 to +5,950 mm/s² |

Each option reuses the existing pair of 400 mm Y rails. The other four options were indistinguishable from the current build under the paired test. Re-run the search after catalog or model changes.

## Verification

Run `uv run pytest tests/test_upgrade_optimizer.py -q` and `node --test web/scripts/upgrade-optimizer.test.mjs`. The tests cover replacement costs, pricing boundaries, protocol parity, eligibility and the case where the third nominal option wins on conservative gain.

---
trigger: always_on
---

# PrintDB Single Source of Truth & Continuous Sync Rule

**PrintDB** (`/Users/jumpybeetroot/Projects/PrintDB`, accessed via the `printdb` MCP server and `src/printsim/schema/printdb_bridge.py`) is the single source of truth for all 3D-printer hardware specs, materials, curves, BOMs, measurements, and physics/math references in PrintSim.

## 1. Always Check PrintDB First
Before adding, editing, or hardcoding any material property, hardware component, fastener/gasket/spacer constant, motor/belt/rail/hotend/fan spec, performance curve, or physics/math equation in PrintSim:
1. Search PrintDB first using `printdb_search` and inspect existing entries with `printdb_get` (or `printdb_resolve_bom` / `printdb_get_curve`).
2. Reuse existing PrintDB records and hydrate them through `src/printsim/schema/printdb_bridge.py` instead of duplicating magic constants in Python or TypeScript.

## 2. Always Add New Verified Data Directly to Tracked `PrintDB/data/`
Whenever a task introduces or refines any of the following in PrintSim, **proactively add or update the corresponding record(s) in PrintDB in the same task** without waiting to be asked:
- **Materials** (`materials/`): metals, composites (e.g., G10/FR4, carbon laminates), polymers, filaments, elastomers, foams, and gaskets (`density_g_per_cm3`, `tensile_modulus_mpa`, `shear_modulus_mpa`, `z_modulus_ratio`, `thermal_conductivity_w_per_mk`, `damping_ratio`, etc.).
- **Hardware & Components** (`components/`): extrusions, linear rails, steppers, belts, hotends, fans, probes, toolhead boards, brackets, standoffs, and assemblies.
- **Physics & Math References** (`references/`): newly implemented or calibrated mechanics models, FEA submodel calibrations, analytical formulas, and dimensionless constants (always include `related_ids` linking to the governed material/component records so `printdb` lint stays clean).
- **Measurements & Curves**: scale-weighed masses, torque-speed, P-Q, R-T, flow/thermal, or ADXL/input-shaper benchmarks.

### Persistence Requirements
- Write directly to tracked `PrintDB/data/` via `printdb_add_record(..., target="data")`. Never leave verified records stranded in gitignored `local/` (if any record was staged in `local/`, run `printdb_promote(all_local=True)` before finishing).
- Always include explicit unit suffixes, the appropriate `verification` tier (`datasheet`, `measured`, `calculated`, `community`), and cited `sources`.

## 3. Always Wire Bridge & Validate Before Finishing
1. Map every new PrintSim catalog entry in `src/printsim/schema/printdb_bridge.py` (e.g., `MATERIAL_PRINTDB_MAP`, rail/stepper/hotend/belt/profile maps) so PrintSim hydrates live from PrintDB.
2. Run `printdb_validate` and confirm `ok: true` with `0` errors and `0` warnings.
3. Run `uv run pytest tests/test_printdb_integration.py -q --tb=short` (or verify parity for all touched catalogs) before declaring the task complete.

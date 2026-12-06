# PrintSim Project Rules (`AGENTS.md`)

Multiphysics 3D printer simulator for engineers and AI design agents.

## 1. Repository Map (`docs/CODEBASE_MAP.md`)
- `src/printsim/`: `schema/` (DSL, catalogs, `printdb_bridge.py`), `geometry/` (`AssemblyModel`, CAD I/O), `fea/` (beam/modal/solid FEM), `kinematics/`, `thermal/`, `gcode/`, `engine/` (`evaluate_printer`, `optimize_design`), `api/` (FastAPI), `cli.py` (`printsim`).
- `web/`: React + TypeScript + Three.js Studio (`docs/STUDIO_STYLE_GUIDE.md`).
- `examples/` (reference YAML specs), `tests/` (pytest suite), `docs/workflows/` (shared agent procedures).
- Consult `docs/CODEBASE_MAP.md` first (refresh via `uv run python scripts/gen_codebase_map.py` after structural refactors); use `grep -rn` + tight line ranges instead of re-reading monolithic files (`printer.py`, `PrinterViewport.tsx`, `builder.py`, `modal.py`).

## 2. Engineering, Data & Architecture Rules
- **SI Inside, Suffixed Units Outside:** Solvers (`fea`, `thermal`, `kinematics`) operate strictly in SI (`m`, `kg`, `s`, `N`, `Pa`, `W`, `K`, `rad/s`). DSL, API, and UI fields always carry explicit suffixes (`_mm`, `_g`, `_um`, `_mpa`, `_hz`, `_mm_s`, `_mm_s2`, `_mm3_s`, `_c`, `_w`, `_n`).
- **Physics Verification:** Every new/changed physics model needs a closed-form analytical or monotonic sanity test in `tests/`.
- **PrintDB Bridge Parity:** Hydrate hardware/material/curve specs through `src/printsim/schema/printdb_bridge.py`. Persist new verified data directly to tracked `PrintDB/data/` (`printdb_add_record(..., target="data")`, never stranded in `local/`), add `related_ids` on references, and verify `printdb_validate` + `uv run pytest tests/test_printdb_integration.py -q`.
- **Full Thread-to-Printer Ingestion:** Whenever the user links a Discord build thread (or asks to add a real-world printer from a thread), do NOT stop at a stand-in preset when the real hardware's CAD/specs exist. Audit every component the printer uses (toolhead, hotend, gantry kit/brackets, belts, motors, beam profile, panels, accelerometer), fetch any missing public STEP/Onshape CAD or datasheets, bake missing CAD assets + superelements (`docs/workflows/add-cad-asset.md`) and add missing `TOOLHEAD_PRESETS`/catalog/PrintDB records so the thread's printer is represented end-to-end, capture the thread evidence via `discord-archive capture`, and wire the exact hardware into `data/touchstones/shaper_benchmarks.yaml` (+ `sweeps:` for controlled A/B runs).
- **CAD, Rail & Viewport Invariants:** Consult `docs/CAD_AND_FEA_PITFALLS.md` before adding/editing CAD assets, rail/superelement compliance, or viewport modal/FEA deformation. Never hardcode per-toolhead IDs or coordinates in `PrinterViewport.tsx` (put placement data in asset `manifest.json`).
- **Pyodide WASM Safety (`src/printsim/wasm_dispatch.py`):** Reachable modules (`schema`, `geometry`, `fea`, `kinematics`, `thermal`, `gcode`, `engine`, `cad_assets.registry`) must NOT eagerly import optional native/web deps (`trimesh`, `ezdxf`, `httpx`, `fastapi`, `build123d`, `gmsh`, `pymoo`) or Pyodide-stripped stdlib (`_multiprocessing`, `sqlite3`, `fcntl`, `termios`). Keep `scipy.signal`/`optimize`/`spatial` imports in-function and serialize worker calls via direct Python callables (never shared `py.globals`). Verify `tests/test_wasm_dispatch.py`.
- **Hot-Path `GlobalSystem`:** Solvers needing global `K`/`M` must accept read-only `system=` (`assemble_global_system`, `fea/beam3d.py`) from `evaluate_printer` rather than re-assembling. Verify `tests/test_shared_fe_system.py`.
- **CI Portability:** Declare all unconditional imports in `pyproject.toml` + `uv.lock`; guard optional-extra tests with `is_cad_available()` / `is_tet_fea_available()` / `is_pymoo_available()`; use `tests/_timing.py` `time_budget(local, shared)` (`shared >= 5 * local`). After adding heavy tests, refresh `scripts/ci_test_durations.json` via `uv run pytest -n auto -q -p no:cacheprovider --durations=0 > durations.txt && uv run python scripts/ci_shard.py --update durations.txt`.
- **Milestone Doc & Confidence Sync:** Batch doc syncs (`README.md`, `ARCHITECTURE.md`, `docs/PHYSICS_AND_MATH.md`, `docs/physics/*.md`, `docs/STUDIO_STYLE_GUIDE.md`, `docs/AI_AGENT_INTEGRATION.md`) once per milestone. When calibrating models or changing confidence scores, update **both** `docs/MODEL_CONFIDENCE_AND_REFERENCES.md` (including Calibration History) and `build_model_confidence_audit()` in `src/printsim/schema/overrides.py`.

## 3. Verification & Zero-LLM CLI Workflow
- **Tests:** Targeted during iteration: `uv run pytest tests/test_<area>.py -q --tb=short`. Final check: `uv run pytest -n auto -q --tb=short` (never run full suite serially).
- **Frontend (`web/`):** `npm run build --prefix web` (runs `web/scripts/check-style.mjs` first; fix violations, never bypass).
- **CAD & Physics Gate:** `uv run printsim check` (all baked assets & presets) and `uv run printsim check --physics` (all examples, ~20 s) or `uv run printsim check <spec.yaml>`. Fix causes instead of adding waivers to `src/printsim/cad_assets/contract_waivers.yaml`.
- **Belt Routing Check (gantry/belt changes):** `uv run printsim cad check-belts <spec.yaml> --xray-out /tmp/belt_xray.png` — inspect the 6-panel X-ray PNG to verify zero pulley/wall clipping (`docs/CAD_AND_FEA_PITFALLS.md` §8).
- **Shaper Accuracy Gate (physics/FEA/catalog edits):** `uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3` (never `--save` to pass; per-machine table: `--arch corexy --compare data/touchstones/shaper_baseline_corexy.json`). Canonical real machines/sweeps live in `data/touchstones/shaper_benchmarks.yaml` (record `evidence`, `x_fits`, `x_recommended`, `firmware` via `uv run printsim parse-shaper-output`; audit gold candidates via `--gold-audit`, `docs/GOLD_STANDARD_MACHINES.md`; verify `tests/test_shaper_benchmarks.py`).
- **Prefer Zero-LLM CLIs & Hybrid CAD:** Use `uv run printsim evaluate|diagnose|compare|sweep` and `uv run printsim cad inspect|bake|verify|preview|fetch-onshape|extract-pulleys|check-belts` instead of ad-hoc `python -c` scripts. Use Onshape MCP (`limit<=20`, `out="/tmp/..."`) for cloud inspection/export and local `build123d` for FEA prep (`docs/AI_AGENT_INTEGRATION.md` §6).
- **Live Studio Handoff:** Start `uv run printsim serve --reload` once per session; rebuild `web/dist` once at handoff and remind the user to hard-refresh. Verify placement with `uv run printsim studio-state --json` (`scene_check`).

## 4. Version Control
- Small focused commits (`feat:`, `fix:`, `phys:`, `ui:`, `test:`, `docs:`, `chore:`). Keep examples passing `tests/test_engine_api.py`.
- Never commit `.venv/`, `web/node_modules/`, `web/dist/`, `.cache/`, `cad_sources/`, or generated `.stl`/`.msh`. Tracked exceptions: `src/printsim/assets/hardware/**/*.glb` and `data/touchstones/{shaper_benchmarks.yaml,shaper_baseline.json,shaper_baseline_corexy.json,hotend_flow_benchmarks.yaml,hotend_flow_baseline.json,belt_pitch_cell_fea.json}`.

## 5. Shared Workflows & Subagents
- **Single-source workflows (`docs/workflows/`):** Procedures live once in `docs/workflows/*.md` with identical thin pointers in `.agents/` and `.claude/` (enforced by `tests/test_agent_workflow.py`):
  - `add-cad-asset` skill → `docs/workflows/add-cad-asset.md`
  - `asset-reviewer` agent → `docs/workflows/review-cad-asset.md` (pass only `category/asset_id`; report verdict verbatim)
- **Workspace subagents** (use `Model="inherit"` for coding agents, `Model="flash"` for `research`/`browser`; never pass `Model="pro"`):
  - `fea-engineer`: `src/printsim/fea/`, `tests/test_fea.py` (Swarm: `gemini-4-neon-high`)
  - `thermal-extrusion-engineer`: `src/printsim/thermal/`, `tests/test_kinematics_thermal.py` (Swarm: `gemini-4-neon-high`)
  - `studio-frontend`: `web/` (Swarm: `gemini-4-neon-medium`, or `neon-high` for complex Three.js)
  - `printer-designer`: `examples/`, YAML design & CLI trade studies (Swarm: `gemini-4-neon-medium` / `gemini-4-hydrogen-high`)
  - `asset-reviewer`: independent read-only CAD asset review (`workspace: "inherit"`)
- Use `workspace: "share"` for parallel writers running concurrent builds/tests. Never poll `manage_task(status)` in a loop.

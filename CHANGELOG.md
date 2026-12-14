# Changelog

All notable changes to **PrintSim** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and PrintSim uses [Semantic Versioning](https://semver.org/) (`0.x.y` while physical multi-machine calibration remains in active progress). Bump versions with `uv run python scripts/bump_version.py <patch|minor|major|X.Y.Z>`.

## [Unreleased]

- *(Add upcoming user-facing changes here before cutting the next release.)*

## [0.10.0] - 2026-12-14

### Added
- **Studio Print Previews, Measured Upgrades & Budget Upgrade Optimizer**:
  - Configured, Recommended, and Stress virtual print preview profiles (`POST /api/print/preview`, `engine/print_preview.py`, `gcode/print_modes.py`) with continuous defect heatmaps and 20–200 µm corner inspection tolerances ([docs/PRINT_DEFECTS.md](docs/PRINT_DEFECTS.md)).
  - Measured-baseline upgrade frequency projection from ADXL CSVs or manual Hz (`POST /api/upgrades/measured`, `printsim compare-measured`, [docs/MEASURED_UPGRADES.md](docs/MEASURED_UPGRADES.md)).
  - Budgeted upgrade package optimizer ranking compatible 2020 CoreXY upgrade combinations by lower-bound improvement (`POST /api/upgrades/optimize`, [docs/UPGRADE_OPTIMIZER.md](docs/UPGRADE_OPTIMIZER.md)) alongside real G-code upgrade timing (`POST /api/upgrades/compare-print`).
  - Simplified Guided setup, target-vs-limit headlines, paired A/B uncertainty & Value-of-Information measurement ranking (`POST /api/compare-ab`, `POST /api/next-measurement`), and accessible dialog focus & chart text summaries.
- **Coupled 2D Melt-Flow PDE & Pressure-Advance Calibration**:
  - Pure-NumPy (Pyodide WASM-safe) 2D axisymmetric non-isothermal melt-flow PDE + 1D segmented metal wall FVM (`thermal/melt_pde.py`) across **19** hotends, validated via `printsim flow-benchmark` (`9.85%` overall / `9.14%` holdout MAPE across 29 cases, `7.1%` zero-fit Kattinger 2023 load-cell MAPE, `2.35 °C` CFD MAE, `2.25 pp` calorimetry MAE, `9/9` sweeps).
  - CAL-16 first-principles Pressure Advance & filament-path compliance calibration (`thermal/pressure_advance.py`: `16.3%` MAPE across 22 Direct-Drive and Bowden touchstones).
- **Live Virtual MCU, MCU C-Core FIL, 3D Virtual Print, Replay Bundles & Paired Firmware Research**:
  - Live closed-loop UDS `klippy.py` Virtual MCU (`sil/virtual_mcu.py`, `printsim virtual-printer`), compiled C-core FIL (`sil/mcu_c_fil.py`, hybrid `c_core_mcus`), 5-firmware 3D SIL comparison including **Serval** (`printsim sil-compare-fw --live-binary`), 3D Virtual Print bead metrology & deterministic Replay Bundles (`printsim virtual-print`, `printsim sil-replay`, Studio `SilTimeTravelDebugger` / `VirtualPrintViewportLayer`).
  - Paired hardware-free `firmware-lab` and `firmware-research` campaign runners (`firmware_control.py` 16 presets, `firmware_drive.py`, `firmware_mechanics.py`, `firmware_print.py`, [docs/firmware_research.md](docs/firmware_research.md)).
  - Planner-agnostic Serval (`dderg/kalico`) SIL bench, 5-feature torture suite, and CI workflow ([docs/SERVAL_SIL_DEV_GUIDE.md](docs/SERVAL_SIL_DEV_GUIDE.md)).
- **Hardware Catalog & Baked CAD Expansion (340 Assets / 298 CMS Superelements)**:
  - Expanded to **30** presets, **35** motors (incl. 48 V / 310 VDC servos), **26** belts/capstan cables (incl. 301 SS steel bands, wire rope, braided polymer & two-stage capstan reducer in `fea/capstan.py`), **24** toolhead presets (**22** baked CAD toolheads: `sheethead`, `takeoff_wc`, `uap_v6`, `fiberstream_cpap`, `p4t`, `rx_toolhead_v55`, etc.), **19** hotends (**17** baked), **15** mounts, **14** gantry kits, and **7** `Highly Experimental` generative SLM/Apex F1 XY-joints & monolithic unibody X-beams.
  - Expanded real-machine shaper benchmark corpus to **97 configurations / 173 axes / 50 controlled A/B sweeps / 90 damping axes** (`7.44%` overall MAPE, `50/50` sweep directions, `4.02%` baseline / `4.01%` live ratio MAPE, `22.36%` damping MAPE) with held-out retrospective validation and blind freeze/score commands (`printsim shaper-freeze`, `printsim shaper-score`).
- **Release & Documentation Hygiene**:
  - Added single-command version bumper (`scripts/bump_version.py`) and automated docs/version/catalog/link drift tests (`tests/test_docs_and_version_sync.py`).

### Changed
- Aligned shaker carriage dissipation, rail friction exclusion in paired firmware replay, raw ADXL window/sample-rate handling, grounded Schur-complement compliant-mount recoil, bolted enclosure panel & spacer mechanics, and wheel packaging (`scripts/package_resources.py`).
- Synchronized all 52 Markdown docs (eliminating broken local links and hardcoded host paths) and expanded [docs/AI_AGENT_INTEGRATION.md](docs/AI_AGENT_INTEGRATION.md) to cover all 33 MCP tools, 53 REST routes, WASM parity, and 71 CLI commands.

## [0.9.0] - 2026-12-01

### Added
- Unified `0.9.0` version across Python, FastAPI, MCP, Pyodide WASM, and Web Studio.
- Initial 3D Web Studio with 2-worker Pyodide WebAssembly GitHub Pages deployment, on-demand `.npz` superelements (incl. 177 Monolith gantry variants), toolhead accessories FEA & Shake&Tune diagnostics, panel spacers, runtime print-settings recommender, Formbot V0.2 & VzBot 330 AWD builds, `printsim check --physics` contract/invariant gate, and initial Kalico SIL/FIL virtual bench.

---
trigger: glob
globs: src/printsim/fea/**,src/printsim/thermal/**,src/printsim/kinematics/**,src/printsim/engine/**,src/printsim/geometry/**
---

# Research & Reuse First

Before implementing a new physics solver, geometry kernel, optimizer, or firmware model:

1. **Check proven open-source libraries first** (`search_web` or `research` subagent) and integrate heavy native tools via optional extras in `pyproject.toml` + clean adapters (keeping a fast NumPy/SciPy fallback where useful):
   - **Meshing & Continuum FEA:** `gmsh`, `scikit-fem` + `meshio`, `SfePy`, `CalculiX` (`pygccx`), `sectionproperties`
   - **CAD / B-Rep:** `build123d` (local B-Rep/FEA prep), Onshape MCP (cloud inspection/export), `trimesh`
   - **Firmware / G-code:** Klipper `shaper_defs.py` / `shaper_calibrate.py`, `fullcontrol`
   - **Optimization:** `pymoo` (NSGA-II/III), `optuna`
   - **Thermal / Fluid:** `ht`, Cross-WLF rheology literature
2. **Cite prior art & datasheets** (library, paper, firmware file, or manufacturer datasheet) and validate against closed-form textbook solutions or reference tool output.
3. **Persist verified specs & references** directly to tracked `PrintDB/data/` via `printdb_add_record(..., target="data")`.

---
trigger: glob
globs: src/printsim/fea/**,src/printsim/thermal/**,src/printsim/kinematics/**,src/printsim/gcode/**
---

# Physics & FEA Solver Rules

1. **Strict SI Internal Representation:** Convert `mm`, `g`, `MPa`, `mm/s` to `m`, `kg`, `Pa`, `m/s` at solver entry; convert back to suffixed display units only in serialization (`to_dict()`).
2. **Matrix Symmetry & Conditioning:** Symmetrize `K` and `M` (`0.5 * (A + A.T)`) before eigensolves; guard against zero-length members, mechanisms, and divide-by-zero in compliance/damping.
3. **3D Beam Sign Conventions:** Local `x` runs `start_node → end_node`; `x-y` bending uses `Iz` with `v'(x) = +theta_z`; `x-z` bending uses `Iy` with `w'(x) = -theta_y` (watch opposite off-diagonal signs).
4. **Benchmarks & Speed:** Keep `tests/test_fea.py` analytical cantilever deflection/frequency errors `< 0.5%`, keep solvers deterministic and fast (`< 100 ms` frame FEM).
5. **First-Principles Decomposition:** Never hide geometric/dynamic effects inside inflated catalog constants or blindly swap ADXL-calibrated constants for quasi-static values without decomposing the physics (exact `ea_static_n` × `dynamic_stiffening_factor`, inner pulley-to-pulley free spans, reflected rotor inertia).
6. **Multi-Axis Verification & Ledger Sync:** Verify both X and Y across architecture classes (2WD Voron, AWD Monolith/VzBot, Bedslinger, Delta) against `docs/community_touchstones.md`, `docs/monolith_discord_benchmarks.md`, and `uv run printsim shaper-benchmark --compare data/touchstones/shaper_baseline.json --max-regression-pp 0.3`. Update `docs/PHYSICS_AND_MATH.md`, affected `docs/physics/*.md`, `docs/MODEL_CONFIDENCE_AND_REFERENCES.md`, and `build_model_confidence_audit()` in `src/printsim/schema/overrides.py` together.

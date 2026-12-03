---
name: benchmark-printer
description: Run a structured multiphysics engineering evaluation, trade study, and AI optimization loop on a 3D printer YAML specification using PrintSim. Use when testing or comparing printer frames, gantries, or hotends.
---

# Benchmark & Optimize a 3D Printer Design

1. **Diagnose Baseline**
   ```bash
   uv run printsim diagnose <spec.yaml>
   uv run printsim evaluate <spec.yaml> --json --no-segments
   ```
   Check hard failures first:
   - **Collisions:** fix any `COLLISION:` diagnostic before optimizing.
   - **Structural / Modal:** if `fundamental_freq_hz < 50 Hz` or `recommended_max_accel_mm_s2` is low, inspect frame bracing (`rear_cross`/`full_truss`), frame profile, X beam (`cf_tube_20x20x2`), and belts (`gt2_9mm`/aramid).
   - **Kinematics:** require `torque_safety_margin >= 1.5x` and `belt_slip_risk == false`.
   - **Thermal:** require `heat_creep_risk == false` (`cold_side_temp_c < 52°C`) and `max_volumetric_flow_mm3_s > peak_volumetric_flow_mm3_s`.

2. **Compare Variants or Sweep**
   ```bash
   uv run printsim compare <base.yaml> -O key=val
   uv run printsim sweep <sweep.yaml>
   uv run printsim optimize <spec.yaml> --iterations 25 --objective balanced --out <improved.yaml>
   ```
   Objectives: `balanced`, `speed`, `rigidity`, `budget`.

3. **Verify & Export**
   Re-run `uv run printsim evaluate <improved.yaml>`, report exact before/after metrics, and export meshes with `uv run printsim export-stl <improved.yaml> --out <printer.stl>` if requested.

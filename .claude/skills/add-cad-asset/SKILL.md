---
name: add-cad-asset
description: Add, re-bake or change a PrintSim CAD hardware asset (toolhead, hotend, gantry bracket, carriage, brace), a port datum, or a TOOLHEAD_PRESETS entry, with every step verified by a command. Use whenever baking CAD, editing asset manifests, or touching toolhead preset offsets.
---

# Add or Change a CAD Hardware Asset

The procedure lives in one shared file so every tool follows the same steps:

**Read `docs/workflows/add-cad-asset.md` and follow it step by step.**

It covers the axis and port conventions, the bake, the `printsim check` gate, the review sheet,
preset wiring, the Studio scene check, tests, the accuracy regression check and the independent
review. Do not work from memory of an older version of this procedure.

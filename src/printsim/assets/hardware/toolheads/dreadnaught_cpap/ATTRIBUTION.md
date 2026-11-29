# Attribution: Dreadnaught Multicore CPAP v1

The files in this folder (`visual.glb`, `superelement.npz`, `manifest.json`, `part_recipe.json`) are
derived from the Dreadnaught Toolhead by Thescarecow (Scarecrow).

- Source: https://github.com/Thescarecow/Dreadnaught-Toolhead (`Dreadnaught Multicore CPAP v1/CAD Files/Dreadnaught Toolhead CPAP v1.02.step`)
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
  https://creativecommons.org/licenses/by-nc-sa/4.0/

These derived files are licensed under CC BY-NC-SA 4.0, not under the MIT licence that covers the
rest of this repository. Non-commercial use only; share adaptations under the same licence.

## Changes made

- Only the `Dreadnaught_CPAP_Chube/Tricore_v1` assembly is used; the Goliath assembly is left out.
- The MGN12H carriage block and fasteners under 100 mm^3 are removed.
- The origin is moved to the centre of the carriage bolt face.
- Solids are tessellated and decimated into a triangle mesh (`visual.glb`) with PrintSim colours.
- The printed parts are voxel-meshed and reduced to a Craig-Bampton superelement (`superelement.npz`).

Third-party hotend, extruder and probe CAD is not part of the source and is not included here.
Produced by `cad_recipes/bake_dreadnaught.py`.

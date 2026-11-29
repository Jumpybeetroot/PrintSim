# Attribution: Sphinx tLW

The files in this folder (`visual.glb`, `superelement.npz`, `manifest.json`, `part_recipe.json`) are
derived from the Sphinx toolhead by the Sphinx Toolhead Project (riley-github).

- Source: https://github.com/riley-github/Sphinx-Toolhead (`Sphinx tLW Assemblies and BOM/voron_sphinx_tLW.step`)
- Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)
  https://creativecommons.org/licenses/by-nc-sa/4.0/

These derived files are licensed under CC BY-NC-SA 4.0, not under the MIT licence that covers the
rest of this repository. Non-commercial use only; share adaptations under the same licence.

## Changes made

- Only the Voron assembly export is used, with its Goliath / CHC XL main body and Voron belt clamps.
- The origin is moved to the centre of the carriage bolt face (7.5 mm along Y).
- Solids are tessellated and decimated into a triangle mesh (`visual.glb`) with PrintSim colours.
- The seven printed parts are voxel-meshed as one body and reduced to a Craig-Bampton superelement
  (`superelement.npz`).

The source holds printed parts only; no hotend, extruder, carriage, probe or fastener CAD is included
here. Produced by `cad_recipes/bake_sphinx.py`.

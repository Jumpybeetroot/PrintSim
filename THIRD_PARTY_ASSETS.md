# Third-Party CAD Asset Licences

PrintSim's own code and data are under the MIT licence (`LICENSE`). The baked hardware assets listed
here are derived from third-party CAD and keep that CAD's licence, which applies to those files
instead of MIT. Each asset folder carries its own `ATTRIBUTION.md`.

This list covers assets added since 2026-11-28. Assets baked before that date are not listed yet.

| Asset | Derived from | Author | Licence | Notice |
|---|---|---|---|---|
| `src/printsim/assets/hardware/toolheads/dreadnaught_cpap/` | [Dreadnaught Toolhead](https://github.com/Thescarecow/Dreadnaught-Toolhead), CPAP v1.02 STEP | Thescarecow (Scarecrow) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | [ATTRIBUTION.md](src/printsim/assets/hardware/toolheads/dreadnaught_cpap/ATTRIBUTION.md) |
| `src/printsim/assets/hardware/toolheads/sphinx_tlw/` | [Sphinx Toolhead](https://github.com/riley-github/Sphinx-Toolhead), `voron_sphinx_tLW.step` | Sphinx Toolhead Project (riley-github) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | [ATTRIBUTION.md](src/printsim/assets/hardware/toolheads/sphinx_tlw/ATTRIBUTION.md) |

CC BY-NC-SA 4.0 means non-commercial use only, credit to the author, and the same licence on
adaptations. The bake script for each asset (`cad_recipes/`) writes the notice, so a re-bake keeps it.

# Third-Party CAD Asset Licences

PrintSim's own code and data are under the MIT licence (`LICENSE`). The baked hardware assets listed
here are derived from third-party CAD and keep that CAD's licence, which applies to those files
instead of MIT. Where present, each asset folder also carries its own `ATTRIBUTION.md` and `manifest.json` `source_url`.

This list covers third-party CAD-derived assets added since 2026-11-28. Assets baked before that date are not all listed yet.

| Asset | Derived from | Author | Licence | Notice |
|---|---|---|---|---|
| `src/printsim/assets/hardware/toolheads/dreadnaught_cpap/` | [Dreadnaught Toolhead](https://github.com/Thescarecow/Dreadnaught-Toolhead), CPAP v1.02 STEP | Thescarecow (Scarecrow) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | [ATTRIBUTION.md](src/printsim/assets/hardware/toolheads/dreadnaught_cpap/ATTRIBUTION.md) |
| `src/printsim/assets/hardware/toolheads/sphinx_tlw/` | [Sphinx Toolhead](https://github.com/riley-github/Sphinx-Toolhead), `voron_sphinx_tLW.step` | Sphinx Toolhead Project (riley-github) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | [ATTRIBUTION.md](src/printsim/assets/hardware/toolheads/sphinx_tlw/ATTRIBUTION.md) |
| `src/printsim/assets/hardware/toolheads/takeoff_wc/` | [Takeoff Toolhead](https://github.com/Kizime123/Takeoff-Toolhead), `Takeoff v2.2 Assembly.step` | Burgo (`Kizime123`) / `TurtleCrawler` | [GPL-3.0](https://www.gnu.org/licenses/gpl-3.0.en.html) | [ATTRIBUTION.md](src/printsim/assets/hardware/toolheads/takeoff_wc/ATTRIBUTION.md) |
| `src/printsim/assets/hardware/toolheads/sheethead/` | [Sheethead](https://www.printables.com/model/1748827-sheethead-voron-sheet-metal-printhead-for-monolith), `sheethead_vzduct-v1.step` | Nicorn | Upstream Printables licence (see source page) | `manifest.json` |
| `src/printsim/assets/hardware/toolheads/uap_v6/` | [UAP V6](https://www.printables.com/model/1353685-uap-v6), `uap-v6.step` | Smolboi | Upstream Printables licence (see source page) | `manifest.json` |
| `src/printsim/assets/hardware/toolheads/fiberstream_cpap/` | [Angry_Tool_Head / Fiberstream](https://github.com/Shamoon78/Angry_Tool_Head), `FIbre_Steam_RIDGA_Goliath_Mgn12_Cpap18.stp` | Shamoon78 / Dr. Rafi / Smolboi | Upstream repository licence (see source repo) | `manifest.json` |
| `src/printsim/assets/hardware/toolheads/p4t/` | [P4T](https://github.com/MonkeyBonkey22/P4T), `P4T CAD V1.4.step` | MonkeyBonkey22 | Upstream repository licence (see source repo) | `manifest.json` |
| `src/printsim/assets/hardware/toolheads/rx_toolhead_v55/` | [RX Toolhead V5.5](https://www.printables.com/model/1779906-rx-toolhead-v55-using-bambu-h2sa1-gear-h2d-hotend), `rx-h2sa1-gear-toolhead-5015-v552-4.step` | Raidy | Upstream Printables licence (see source page) | `manifest.json` |
| `src/printsim/assets/hardware/hotends/trianglelab_chc_xl/` | [UAP V6 CHC XL Assembly](https://www.printables.com/model/1545102-uap-v6-chc-xl-goliath-ecas), `uap_chc_xl_assembly.step` | Community / Trianglelab | Upstream Printables licence (see source page) | `manifest.json` |
| `src/printsim/assets/hardware/hotends/peopoly_lancer_long/` | [Peopoly Magneto X Design Files](https://wiki.peopoly.net/en/magneto/magneto-x/magneto-x-design-files), `Lancer-ToolHead.STEP` | Peopoly | Upstream Peopoly licence (see source wiki) | `manifest.json` |
| `src/printsim/assets/hardware/hotends/bambu_h2d_hotend/` | Extracted from [RX Toolhead V5.5 STEP](https://www.printables.com/model/1779906-rx-toolhead-v55-using-bambu-h2sa1-gear-h2d-hotend) | Raidy / Bambu Lab geometry | Upstream Printables licence (see source page) | `manifest.json` |
| `src/printsim/assets/hardware/mounts/board_mount_archetype_breakneck/` | [Archetype Breakneck (Marc's version)](https://www.printables.com/model/1098846-archetype-breakneck-marcs-version) | Marc / Armchair Heavy Industries | Upstream Printables licence (see source page) | `manifest.json` |
| `src/printsim/assets/hardware/mounts/board_mount_archetype_shorty/` | [Armchair-Usermods EBB36 Shorty](https://github.com/Armchair-Heavy-Industries/Armchair-Usermods/tree/main/files/Archetype/EBB36_Shorty_Mount_For_Archetype) | `neon.blue` / Armchair Heavy Industries | Upstream repository licence (see source repo) | `manifest.json` |
| `src/printsim/assets/hardware/gantry_brackets/monolith_*` (177 variant stations) | [Monolith_Gantry](https://github.com/Monolith3D/Monolith_Gantry) & [LDO_Monolith_Gantry_Kits](https://github.com/Monolith3D/LDO_Monolith_Gantry_Kits) | Monolith3D / LDO Motors | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Monolith_Gantry) / upstream LDO kit licence | `manifest.json` |

Each third-party asset retains its upstream terms (e.g. CC BY-NC-SA 4.0 requires non-commercial use, attribution, and ShareAlike; GPL-3.0 requires attribution and copyleft on adaptations). Where a bake script writes `ATTRIBUTION.md`, re-baking preserves it.

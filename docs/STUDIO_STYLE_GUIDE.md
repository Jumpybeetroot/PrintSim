# PrintSim Studio Style Guide

This is the source of truth for how the web studio (`web/`) looks and behaves. Read it before
changing anything under `web/src/`. It applies to people and to AI agents equally.

- **Tokens and base styles:** [`web/src/styles.css`](../web/src/styles.css) importing 11 ordered partials under [`web/src/styles/`](../web/src/styles/) (`tokens.css` holds `:root`; `layout.css`, `analysis.css`, `viewport.css`, `panels.css`, `modals.css`, `print-payoff.css`, `printDefects.css`, `printModes.css`, `upgrade-optimizer.css`, `upgrade-print.css` hold component and feature rules)
- **Automated check:** [`web/scripts/check-style.mjs`](../web/scripts/check-style.mjs), run by `npm run build --prefix web` (scans every `web/src/**/*.css` and `web/src/**/*.tsx` file)
- **History of how it got here:** [`STUDIO_UI_OVERHAUL.md`](STUDIO_UI_OVERHAUL.md)

The check enforces the mechanical rules (section 11). The rest of this guide is judgement that a
script cannot check, so it relies on you.

---

The [paired firmware lab](KLIPPER_KALICO_SIL_AGENT_GUIDE.md#paired-kalico-firmware-lab) has a standalone offline report. Keep its units, scenario labels and simulated evidence visible when interpreting plots alongside Studio.

The offline [research dashboard](firmware_research.md) has a schematic machine, relative motion traces and absolute bead coordinates. Keep the camera independent of the data, text equivalents for numerical values, keyboard-accessible controls and a common playback clock. Label training, unseen jobs and deliberate faults separately. Keep a full replay ID visible so the user can inspect the original samples.

The [offline evidence tables](firmware_research.md#reading-the-evidence) show numerical values alongside signed bars, independent and continued material costs, and raw and shifted errors. Keep the tables usable without JavaScript.

For [paired extrusion scores](firmware_research.md#friction-and-extrusion), display both schedules on print rows. Label which schedule enters the decision and keep the table hidden on motion-only rows.

For the [drag observer](firmware_research.md#adaptive-drag-campaign), distinguish the last accepted force from the live estimate. Scrubbing an expired sample must show that no fresh estimate is available. Hide the observer on reference rows.

For acceleration runs display accepted dynamic windows and vetoed ticks with distinct units. Show the time of the last live reading separately from the scrubbed value.

In the [motion study](firmware_research.md#motion-preview-and-pressure-timing), display all three extrusion costs with the scored policy marked explicitly. Distinguish runs over budget from the number of missed measurements.

The [contour study](firmware_research.md#contour-constrained-preview) uses the same spatial scale for each local peak. Show query and nearest times separately because the worst locations can differ.

Label a [rapid withdrawal](firmware_control.md#withdrawal-rule) with the detection time, including the sensor delay. Keep the first scheduled velocity change separate.

In precision reports, keep the shared pre-interrupt cursor distinct from the 8 kHz detail slider. The close-up uses identical X/Y scales, separate same-time dots for planned and modeled XY, and a labeled red segment for the nearest pair. Keep contour direction and time visible in text. Plot supply voltage on a local scale and drive power with a signed zero. When a validation job is selected, overlay its candidate and its own reference.

The local lab report keeps the same time cursor when switching motor, thermal, packet and motion plots. Show rejected gain trials, units, budget violations and held-out validation separately from training scores.

## 1. Principles

1. **One system, no one-offs.** Every size, colour, radius and weight comes from a token. If the
   value you want is not a token, use the nearest one. Do not add a new value for one element.
2. **Colour means something.** Blue is interactive or selected. Green, amber and red are status.
   Purple is beta/generative. Everything else is neutral. Never use colour as decoration.
3. **No boxes inside boxes.** The card is the only bordered container in a sidebar. Inside a card,
   group with dividers, fill or a left bar (section 5).
4. **Say it once.** A value appears in one place. A control appears in one place. Do not repeat
   a read-out next to the input that already shows it.
5. **Readable by default.** Nothing below 11px. Nothing truncated that the user needs to read.
   Names, not identifiers. Real unit glyphs.
6. **Usable without a mouse.** Every control has a name, a visible focus ring and a 24px target.
7. **Label incomplete prices.** Show the known subtotal and the missing hardware when a BOM is incomplete. Use “Unknown” for its total. Show a cost delta only when both builds have complete prices.

---

## 2. Tokens

All defined in the `:root` block of `web/src/styles/tokens.css` (imported first by `styles.css`). Use the variable, never the literal.

### Surfaces and text

| Token | Value | Use |
|---|---|---|
| `--bg` | `#0b0f16` | Page background |
| `--panel` | `#121822` | Sidebars, top bar, menus |
| `--panel-alt` | `#171e2b` | Cards, default buttons |
| `--panel-hover` | `#1e2736` | Hover and open states, tooltip |
| `--inset` | `#0d121b` | Inputs, tiles, neutral pills |
| `--border` | `#252f42` | Borders and dividers |
| `--border-strong` | `#37445c` | Hover borders, menu and tooltip outlines |
| `--text` | `#e6ebf4` | Primary text |
| `--text-2` | `#c2cddd` | Section titles, secondary text |
| `--muted` | `#8c9bb3` | Labels, helper text |
| `--ink` | `#08101c` | Dark text on a bright fill (rare) |

### Colour roles

| Role | Solid | Text tint | Meaning |
|---|---|---|---|
| Accent | `--accent` | `--accent-text` | Interactive, selected, live |
| Primary fill | `--accent-strong` / `--accent-strong-hover` | (white text) | The one filled button per area (`#0c8ad8` on hover) |
| Teal (secondary series) | `--teal` | `--teal-text` | Secondary data series and viewport overlays (`#14b8a6` / `#5eead4`) |
| Good | `--green` | `--green-text` | Passing, improved, recommended |
| Caution | `--amber` | `--amber-text` | Warning, limiting, needs attention |
| Bad | `--red` | `--red-text` | Critical, failing, worse |
| Beta | `--purple` | `--purple-text` | Beta and generative features only |
| Ko-fi support | `--kofi` | (white/cup icon) | Top-bar Ko-fi support pill (`#ff5e5b`) |

Tinted backgrounds and borders use the channel triplets: `rgb(var(--accent-rgb) / 0.12)`.
Standard strengths are **0.12** for a fill and **0.4** for a border. Available triplets:
`--accent-rgb`, `--teal-rgb`, `--green-rgb`, `--amber-rgb`, `--red-rgb`, `--purple-rgb`, `--kofi-rgb`, `--muted-rgb`,
`--border-rgb`, `--panel-rgb`, `--inset-rgb`.

Use the `*-text` tint for coloured **text** on dark surfaces. The solid colour is for bars, dots
and borders.

### Type

| Token | Size | Use |
|---|---|---|
| `--fs-xs` | 11px | Labels, pills, helper text, table cells. **The floor.** |
| `--fs-sm` | 12px | Inputs, buttons, body text in panels |
| `--fs-md` | 13px | Base size, brand subtitle |
| `--fs-lg` | 15px | KPI values, brand |
| `--fs-xl` | 20px | Large figures |
| `--fs-2xl` | 32px | The composite score only |

- **Weights:** 400 body, 500 labels and buttons, 600 titles and emphasis, 700 key figures. Nothing else.
- **Fonts:** `var(--font)` (Inter, self-hosted through `@fontsource-variable/inter`) and
  `var(--font-mono)` for code. Buttons and inputs inherit the font; do not set `font-family` elsewhere.
- **Uppercase** is for section titles, table headers and tile labels (`.kpi-label`) only, with
  `letter-spacing: 0.04–0.06em`. Never uppercase a value or a pill. A unit inside an uppercase
  heading goes in `<span className="heading-unit">(µm)</span>`, or it renders as `(ΜM)`.
- Numbers that change or line up in columns use `font-variant-numeric: tabular-nums`.

### Shape and spacing

- **Radius:** `--radius-sm` (4px) for small inline elements, `--radius` (6px) for everything else,
  `--radius-pill` for pills and chips. `50%` for dots. 1–2px only for thin bars.
- **Spacing:** 4px grid. Use 4, 8, 12, 16. Use 2 and 6 only inside dense rows. Card padding is
  12px, gap between cards 12px, gap between fields in a card 8px.

---

## 3. Layout

```
top bar (48px)        brand | [Guided | Standard | Engineer] | Find ⌘K, Guide ?, Undo, Optimize, Export, Set baseline/Compare, Save/Load, GitHub, Ko-fi, [Re-Simulate]
pane switch           only below 1100px: Design | 3D View | Results
workspace             left sidebar 330px | 3D viewport | right sidebar 360px
```

- **Studio guide and settings search**
  - **Guide** and **?** outside form fields open a searchable dialog in every mode. **Explain result** selects the topic for the current goal. Use `StudioDialog.tsx` for focus containment and return. Avoid triggering app shortcuts while another modal is active.
  - Keep the five goal names and displayed limit labels searchable. Show up to three direct matches from **Find** under **Jump to a setting**, with the same mode labels and navigation. Enter opens the first topic. When only settings match, Enter focuses the first one so the reader can confirm before switching workspaces.
  - Topics in `studioGuide.ts` have a question, concise steps, a practical tip, destinations and a page in the [illustrated guide](USER_GUIDE.md). Show results only for the current simulation. Omit controls that require unavailable data or a different machine. Label any required mode change on the action itself.
  - Guide actions navigate without applying parts or changing targets. Reopening the guide returns to the last selected topic. **Next** and **Previous** follow the PDF order. Use `**Control name**` in steps for short, visible UI labels. On narrow screens use **Topics** to switch between the index and the article. **Find** jumps to a field. Keep exact field IDs for Guided and the regular editors.
  - **Record a test** links to the [one-page worksheet](../output/pdf/PrintSim-Comparison-Worksheet.pdf) as well as the guide. Keep paper and app navigation synchronized using the [handbook build instructions](../ARCHITECTURE.md#studio-guidance-and-practice-prints).
  - **Acceleration limits** labels the solver’s active constraint, even if rounded values tie. Use a common zero-based scale for active limits. Mark idealized motors and belts as **Excluded**. Suppress the chart when a drive stalls, the current pose collides or the solve is stale. The **Shaper focus** presets name the one flexible subsystem. The individual switches change one subsystem at a time. **Full Machine** restores all six.
  - **Shaper graph** goes to the spectrum. **Shaper focus** goes to the subsystem controls. Open the spectrum on the same axis as Overview and preserve the reader’s axis choice while the simulation updates. Label the peak and fitted frequency separately. **Shaper choice and diagnostics** expands close calls, firmware and ZV readiness for the visible axes.
  - **Stiffer Frame** opens **View flex**. Use the same structural flex values to label the load axis in Overview, Guide and Compare. Net displacement can be smaller when frame and toolhead deflections partly cancel. **Best Value** opens the **Bill of materials** and shows total build cost divided by limiting resonance. Keep the budget optimizer’s purchase price separate from both this ratio and the price difference between two builds.
- **Workspace modes (`.topbar-mode-switch`):** A single 3-tier mode (`Guided` | `Standard` | `Engineer`, persisted via `studioStorage.ts`) drives the whole UI:
  - **Guided** opens a single printer chooser on first use. **Your machine** in the Design pane combines the chosen printer, optional Klipper import, filament, goal and optional performance target. Stock builds can go straight to **See my limits**. Modified builds can open just the sections that changed.
    - **Choose Your Printer** accepts model and size words in any order. **Show all printers** clears an unsuccessful search. **How to use Studio (PDF)** opens in a new tab and leaves the selected printer and filter intact.
    - **Detailed setup** opens the optional branching walkthrough (`GuidedWalkthroughModal.tsx` and `guidedWalkthrough.ts`). Family selection filters the models and keeps the current machine until a specific model is chosen. The walkthrough narrows parts by frame, enclosure, drive, toolhead and bed mount. **Review now** goes directly to the machine summary. Saving a baseline is optional. **See my limits** selects Results and focuses Overview. **View in 3D** selects the assembly view. Keep dialogs visible across responsive pane changes.
    - **Machine editors** cover Setup (including Klipper `printer.cfg` import), Frame & Panels (size presets & custom dims, profile/material/uprights/joints, bracing/halo/portal/backbone/fill, open vs. clip-in vs. bolted panels, explicit top-panel toggle, per-wall materials, gaskets/spacers, heated chamber, benchtop feet/suspension), Motion & Belts (gantry kit, 2WD/AWD, XY-joints, belts/core/pulley teeth/tension/double-shear/routing, X-beam & material, rails/orientation/grade/preload/mass, standard XY steppers/current/voltage, and standard Klipper input shaper — keeping experimental FOC / Ouroboros / Kalico smoothers out of Guided Mode), Toolhead & Hotend (toolhead/material/construction, extruder, onboard fans vs. CPAP, Z-probe, umbilical, compatible hotends, nozzle size/material, heater), and Bed & Z-Axis (Z architecture/mechanism/rails, bed plate thickness/material/temp/heater, bed mount). Offer a separate action to save the customized machine as a baseline.
    - **Compare parts** opens the configured machine summary, an on-demand **Simulate & Compare** hub (`GuidedCompareModal.tsx` + `guidedComparisons.ts`) for head-to-head comparisons across Toolheads, Panels & Enclosure (including top-panel & gasket tests), Hotends & Nozzles, Gantry & Belts, Frame/Bracing/Feet, X-Beam & Rails, Motors & Power, Probes & Mounts, Bed & Z-Axis, and real G-code print timing (`UpgradePrintComparison`), alongside the live baseline KPIs, applied upgrade parts, and diagnosed bottleneck choosers.
    - Lead Overview with the modeled limit, what sets it and what to check next. Show configured acceleration separately. Compare a requested acceleration or the flow required by print speed × layer height × line width against modeled capacity. Show headroom or shortfall, give critical issues priority and label upgrades optional when the target is met. **Edit goal** returns to Design. Share goal and target values with the walkthrough, comparison tools and saved settings. Simulate the selected configuration on demand and show its current and predicted goal metric, cost change when both builds are priced, and an expandable list of affected settings. **Apply to build** commits the previewed configuration. Guided, Review, Compare, and Standard use the same chooser. Keep **Save build**, **Compare**, and **Share link** in the Compare footer. The **Compare** drawer (`BaselineCompareDrawer.tsx`) collapses identical zero-delta rows behind a concise identical-state summary when specs match, leads with the selected goal, causal edits, limiter shifts, break-even BOM quotes for unpriced parts, and paired A/B uncertainty verdicts (`indistinguishable` vs. `supported gain`) when available, and enforces accessible dialog focus management (initial focus, `Escape` to close, focus return to opener). The **ADXL Calibration** panel (`AdxlCalibrationPanel.tsx`) surfaces parameter-identifiability diagnostics (`confounded_pairs`, `competing_fits`, and `recommended_next_measurement`), and the **Klipper `printer.cfg` Import** flow previews provenance-tagged fields (`config_imported` vs. `kit_default`), separates configured vs. measured shaper frequencies, and lists omitted fields before applying. Studio spectra, workspace heatmaps, and comparison charts expose keyboard-navigable salient points and screen-reader-friendly text/table equivalents (`aria-label`/`aria-describedby` + peak/limit summaries). Top bar hides `Optimize`, `Export`, and `Re-Simulate`.
  - **Standard:** Upgrade-focused `Printer` panel that keeps active upgrade knobs front-and-center (bracing, benchtop feet, enclosure, belts, motors, toolhead/hotend, bed plate, Kalico / FOC & Belt-Counter) while collapsing rarely-changed base-machine dimensions (`Base Machine & Frame Size`, `Base Bed Size & Heater`, `Custom Mass & Nozzle Geometry`, `Belt Tension Mismatch & Thermal Drift`) into 1-line live-summary accordions (open by default in Engineer; auto-expanded by `⌘K` search). Hides `Faults`, `Sim`, `Parts & Topo`, `YAML`, `G-code`, and physics overrides; shows `Overview` / `Shaper` / `SIL` / `BOM` results with plain-English KPI subtitles.
  - **Engineer:** Full engineering suite (`Printer`, `Parts & Topo`, `YAML`, `G-code`; `Overview`, `Shaper`, `Belts`, `SIL` — including `SilBenchPanel.tsx`, `SilTimeTravelDebugger.tsx`, and 3D `VirtualPrintViewportLayer.tsx` playback in `PrinterViewport.tsx` — `Deep`, `BOM`; physics model overrides; Pareto / Sign-Off / DXF).
- **Discoverability & Experimentation Safety:**
  - Keep the requested target, configured motion setting and predicted limit distinct. **Use configured** copies the current value into the acceleration target. Flag a configuration below target even if the prediction has headroom. Show the flow required by the three slicer dimensions as they change.
  - **Move Head** maps pointer input through the bed outline in the SVG viewBox. Withhold previous pose readings while the position changes. Surface clearance conflicts before performance estimates. Keep the position panel scrollable within the visible viewport.
  - In Flex and Vibration, retain the selected load or mode and its reading when controls are collapsed. Distinguish structural mode frequency from the axis frequency with drive compliance. Focus the limiting mode by number. **R** resets the printer view. **F** toggles expanded 3D view on wide screens.
  - **G-code** offers plain-text import, a two-layer practice rectangle and a return to the built-in cube. Confirm replacement of nonempty text. A source-line action selects the move for custom prints. Keep generated cube references as text. Explain persistence limits in the editor and **Save / Load**. Keep the 8 MiB file limit separate from the saved-text limit.
  - In **BOM** show stock lengths in mm and the related cutting plan. Keep the controls usable on narrow screens and wait for the current calculation before enabling CSV download.
  - The printer chooser shows build volume and motion system for each preset. Selecting a row reveals hardware details. **Use this printer** keeps edits when confirming the current model. Confirm before replacing an edited build. A different printer establishes its stock baseline after a successful solve. **Use & import printer.cfg** opens the import preview against that printer.
  - **Compare upgrades** pins the displayed preview and lets the builder choose a second option. Show both goal readings and added costs against the current build, with stock or the saved baseline for reference. Either column can apply the exact build it previews.
  - In the baseline **Compare** drawer, show the signed price difference in dollars or **Unknown** when a price is incomplete. **Check uncertainty** runs only on request. Use the current filament, nozzle position and mesh for both builds. Label the paired metric explicitly. Higher Accel uses achievable acceleration, Less Ringing uses the lower X/Y frequency, and Stiffer Frame uses maximum combined deflection, where lower is better. These last two can differ from the limiting-axis frequency and inertial flex in the nominal table. Flow and cost per Hz support nominal comparisons only.
  - Label the original comparison as the pinned baseline. Repeat the two nominal values from the paired solve under shared conditions in the drawer and its Markdown export. Show the modeled 90% prediction interval for current minus baseline, the probability of improvement and the paired sample count together. Explain that historical coverage varies by printer. Hide paired analysis for changes to simulation conditions alone.
  - In **Compare**, [Use a measured baseline](MEASURED_UPGRADES.md) keeps measured and simulated frequencies distinct. Clear stale results when the pair changes. The [upgrade optimizer](UPGRADE_OPTIMIZER.md) shows purchase costs, search coverage and the uncertainty of each proposed gain before applying changes.
  - The [Print](PRINT_DEFECTS.md) toolbar shows **Configured** and **Recommended** acceleration side by side. Recommended follows **Achievable Max Accel** in either direction. Link the limiting factor to the guide’s live comparison, give the difference and put caps or targets above achieved peaks. Retain keyboard focus through loading and when closing the guide. Distinguish the dashboard reference job from the selected preview. Hide stale paths while a new run is pending. Keep the scale fixed across layers and tolerance changes, distinguish warning spans by thickness and tolerance exceedances by marker size, and give whole-job counts. Keep the part between both toolbars on narrow screens and preserve manual camera adjustments until **Fit print** or a new run.
  - **Find next measurement** ranks tests on the baseline by expected decision gain per effort. Show the first informative test with its time, instructions and estimated chance of changing the preferred build. Keep the interval available when measurement ranking is canceled or fails. Cancel pending work and discard results if the drawer closes, the goal changes or either build changes.
  - **Compare all**, the individual preview, and the pinned comparison lead with the same metric. Hotends lead with maximum flow for the active filament. Gantry and belt options use the selected goal, with achievable acceleration for a flow goal. Show the added cost next to the primary change and the current and predicted values for secondary effects, with losses first. Keep the hotend mount requirements visible before applying. **Review** opens the simulated option, and **Apply to build** installs it.
  - Keep **Original order** as the default. Let builders sort checked options by performance gain or lowest added cost. **Only show improvements** uses the metric and precision displayed in the table. Keep pending and failed previews visible under **Unconfirmed previews**.
  - **Target and budget** in **Compare all** accepts print speed, layer height and line width for a hotend flow target, or achievable acceleration for a gantry and belt target. Show the current build’s margin and each candidate’s headroom or shortfall. The optional spending limit applies to added cost from the current build. Keep unpriced alternatives visible as **Price unknown**. Store the targets and limit with the builder’s Studio settings.
  - **Compare on this print** opens the chosen upgrade category and starts timing the G-code already in Studio or the file selected in a comparison. The print source follows the user between hotend and gantry comparisons. Each category keeps its own hardware estimates. **Compare on a print** also offers a fixed benchmark.
  - Show the current build as soon as its time is ready. Add upgrades as their previews finish, with the greatest time savings first and added cost alongside. Lead with the best result checked so far. If all timed rows tie at 0.1 s precision, state that directly and distinguish a partial set of estimates from a complete comparison. Retain any cost saving. Show peak requested flow and the motion limits that affect this print beneath the result. Returning from **Review** restores the comparison.
  - Each completed upgrade in the print results offers **Review** and **Skip**. Skipping hides that option for the build until the builder restores it under **Skipped suggestions**. Reviewing a print result keeps its place in the time-savings ranking.
  - After a reviewed upgrade is applied successfully, show the print name, modeled time before and after, and added cost. **Undo** restores the preceding build using Studio’s change history.
  - **Back to comparison** restores the list, its controls and keyboard focus on the reviewed option. **Previous** and **Next** follow the visible, sorted results as previews finish. Selecting two completed rows opens their side-by-side comparison, where either option can be applied independently.
  - Each preview and apply action belongs to one upgrade category. Compare compatible hotends for flow, or compare gantry and belt options for motion. After a builder applies one option, use the updated build for the next comparison.
  - In Guided **Review**, show the parts required by applied hotend and gantry changes against the saved baseline. Include modeled quantities, the cataloged hotend mount, and the change in the selected goal.
  - **Skip suggestion** moves to the next recommendation. **Skip this option** hides the selected part and keeps the alternatives available. **Skipped suggestions** restores individual choices. Store these preferences with each build and keep critical diagnoses visible.
  - Flow and temperature recommendations list named, compatible hotends for the installed toolhead and filament target. Show required mounts in the chooser and explain when the catalog has no matching replacement.
  - Show the hotend and bed heat-up results independently. Each has a target and either an elapsed time, a timeout, or an unreachable status. A hotend can physically reach a temperature above its rating. Display that rating alongside the modeled heat-up and identify the limit in flow recommendations.
  - An empty bed temperature uses the active filament's default. Show the resolved default when available, allow an explicit target throughout the supported 20–160 °C range, and offer **Use filament default** to clear it. Include the distinction between an explicit target and the filament default in change history and build comparisons.
  - Offer 3, 4, and 5 mm solid 5052 aluminum sheet for bolted enclosure panels. Apply the selected thickness to each fitted face and omit an already installed package. The manual frame editor supports mixed materials.
  - Belt tension, carriage mass, and drive current share slider and numeric-entry controls across workspaces. Show the exact preset value in both and commit a completed edit once.
  - **Settings Search (`⌘K` / `Ctrl+K`, `SettingsSearchModal.tsx` + `settingsSearch.ts`):** Accessible from the top bar (`Find ⌘K`) and Design sidebar (`Find setting…`); searches settings across all modes, shows a mode badge for hidden settings, switches mode if needed, expands parent `<details>`, scrolls, and highlights the target control.
  - **Global Undo (`⌘Z` / `Ctrl+Z`) & Top-Bar `↶ Undo`:** Available whenever edit history exists, regardless of active tab or mode.
  - **Modified-from-Stock Diff & Per-Field Revert (`ModifiedChangesPopover.tsx` + `specDiff.ts`):** Compact `N modified` pill in both Guided and Standard/Engineer headers lists every changed field vs. stock with 1-click jump, single-field `Revert`, and `Reset all`, paired with subtle accent dots on modified section-jump chips and wizard steps.
  - **Live Cost/Mass ROI, Standard Top-Limit Strip & `?` Metric Guide (`MetricsPanel.tsx`):** Change Impact shows live estimated cost and printer/moving-mass deltas; Standard Overview surfaces a compact `#1 Top Limit` strip with an upgrade chooser; `?` next to the composite score opens a plain-English guide to Accel, Resonance, Flex, and Flow.
  - **3D Click-to-Edit, Up-Front Move Head & Collision Check, Collapsible Sidebars (`F`) & Camera Reset (`R`) (`PrinterViewport.tsx`, `NozzlePositionControl.tsx`):** Clicking any part in 3D pins its inspect card with a 1-click `Edit <Section> Settings →` button; the 3D viewport top HUD surfaces a mode-independent **Move Head** popover (`0–100%` nozzle-driven X/Y/Z positioning across all architectures with an interactive 2D bed pad showing both the nozzle and the offset X-beam/gantry, live directional clearances & collision callouts, and inline X/Y input shaper frequency readout), mirrored by a quick **Nozzle Test Location** strip at the top of the Shaper tab (keeping Engineer's **Panel Shell Mesh** section strictly for MITC4 mesh density); desktop viewport HUD includes left/right sidebar collapse toggles, `3D Focus` (`F`), and `R` to reset camera framing.
- **Top bar:** neutral `.btn` buttons and exactly one `.btn.primary` (Re-Simulate, shown in Standard & Engineer). Menus are
  plain lists (`.topbar-menu-item`); keep items neutral except explicit status feedback (`.deep-verify.verified`, `.share-copied`).
- **Left sidebar:** the pinned `.design-header` (expandable printer-type picker `.printer-picker`, Filament, auto-save) sits **above** the
  tabs because it applies to every tab. Do not put it back inside a tab.
- **Printer tab:** `.section-jump` is a sticky jump bar. Each top-level section card carries
  `data-design-section="<id>"`, and the list of sections is `DESIGN_SECTIONS` in
  `DesignPanel.tsx`. **Adding a section means adding both.**
- **Sidebars scroll, cards do not shrink.** `.sidebar-scroll > *` has `flex-shrink: 0`. Never
  remove it: without it, cards with `overflow: hidden` are squashed and clipped.
- **Narrow screens:** below 1100px the workspace shows one sidebar beside the viewport, chosen by
  `.pane-switch`; below 720px it shows one pane at a time. Any new top-level pane must work in
  that scheme. Check 1440, 1024, 768 and 375px wide before finishing.

---

The Gantry panel groups the optional Shake&Tune sweep end, acceleration per Hz, pulse-only excitation and command RMS speed in **Resonance test settings**, immediately below Shaper Firmware. Empty numeric inputs use the simulation defaults. An explicit RMS speed overrides a pulse-only speed inferred from the configured excitation.

## 4. Containers

### The card

`.section-card` is the only bordered container in a sidebar: `--panel-alt` fill, `--border`
outline, 12px padding. Its heading is `.section-title` (11px, uppercase, `--text-2`), optionally
with one neutral pill on the right.

Do not give a card a coloured border to make it stand out. The exception is `.impact-card`,
which appears only after a change and is highlighted on purpose.

### Inside a card: no boxes within boxes

| You need | Use | Looks like |
|---|---|---|
| A titled sub-section | `.sub-block` + `.sub-block-title` | Top divider, no box |
| Collapsible advanced settings | `<details className="sub-accordion">` | Top divider, chevron, summary tag on the right |
| A metric tile | `.kpi-box` in `.kpi-grid` / `.kpi-grid-3` | `--inset` fill, no border |
| A helper note | a `*-note` class | Fill only, no border |
| A list of ranked items | rows separated by `border-top: 1px solid var(--border)` | Like `.top-cause-row` |
| A status callout | 3px left bar in the status colour + a faint tint | Like `.diag-item`, `.modal-mode-item` |
| An Advanced Mode override strip | `.model-override-strip` (fill-only `--inset` + 2px left bar, `--accent` when `.overridden`) | Hidden unless Advanced Mode is ON; expandable compact inputs + Reset |

Dividers are solid `1px solid var(--border)`. **Dashed lines mean "drop a file here" or "nothing
here yet"** and nothing else.

Gradients are for **data** only: colour-scale legends, hatching, chart swatches and the 3D
backdrop. Never on a button, card, pill or banner.

---

## 5. Controls

Undo and baseline reset restore the inputs that produced the displayed result. Keep the committed filament, nozzle position, mesh resolution and G-code together with each snapshot. Update the controls and the values used for the next solve at the same time.

### Buttons

| Class | Use |
|---|---|
| `.btn` | Default. Neutral fill, neutral border. |
| `.btn.primary` | The single main action of an area (Re-Simulate, Run Part FEA, Apply YAML). One per area. |
| `.btn.ai` | Purple-tinted, for generative actions only. |
| `.btn.pareto`, `.btn.deep-verify` | Accent-tinted secondary actions. |
| `.chip-btn` (+ `.active`) | Small filter or jump chips. |

Hover changes the fill to `--panel-hover` and the border to `--border-strong`. Do not invent
hover colours. Disabled is `opacity: 0.5`.

A toggle button must set `aria-pressed`, not only an `active` class.

### Fields

```tsx
<div className="field-row">
  <label htmlFor="dp-belt-type-7">Belt Type</label>
  <select id="dp-belt-type-7" …>
</div>
```

- One field per `.field-row`. Put fields side by side with `.field-grid-2` or `.field-grid-3`.
- **Long option names:** if either select in a pair has long options, use `.field-grid-2.stack`
  (full width each) or `.wide-first` / `.wide-last` (2:1). Do not leave a select truncated.
- Inputs, selects and text areas use the base styles. Do not restyle them per component.
- **Sliders:** a `.slider-row` with the range input and, where precision matters, a
  `.tension-num-input` number box beside it. When the number box is present, do not also print the
  value in the label; the label may carry context ("stock", "lever arm") or a status pill.
- **Checkboxes:** `<label className="checkbox-row"><input type="checkbox" /> Text</label>`. The
  text sits next to the box.
- **File inputs** use the native control; the base styles dress it as a button. Give it an
  `aria-label`.

### Labels and units

- Format is **`Name (unit)`**: `Width (mm)`, `Belt Tension (N)`, `Heater (W)`. Not `Width mm`,
  not `Heater W`.
- Sentence-style title case, no trailing colon.
- A label describes the field. Explanations go in a `title` (section 8) or a hint line, not in the label.

---

## 6. Pills and tags

Defined once, under "Pills & tags" in `styles.css`. Every small tag is one of three kinds:

| Kind | Looks like | Use for | Classes |
|---|---|---|---|
| **Neutral** | `--inset` fill, `--border`, `--text-2` | A read-out or label: `X 450g / Y 1050g`, `3mm Acrylic`, `FLEX` | `.badge-pill`, `.sub-block-tag`, `.sub-accordion-tag`, `.tension-hz-pill`, `.mount-pill`, `.sens-badge`, `.cause-kind-tag`, `.deep-accordion-badge`, `.modal-severity-pill` |
| **Status** | Tint + text tint in green / amber / red | What a value **means**: ok, warning, limiting | add `.ok`, `.warn`, `.bad` / `.danger` to the above |
| **Accent** | Accent tint | Selected or live; purple for beta | `.saved-active-badge`, `.changed-dot-label`, `.badge-pill.info`, `.mount-pill.info`, `.modal-severity-pill.info`, `.beta-pill` |

Rules:

- **Default to neutral.** A pill is coloured only when its colour tells the user something.
- One shape: pill radius, 11px, weight 500, `1px 8px` padding, never uppercase, never wraps.
- **To add a pill, reuse an existing class.** If you add a new pill class, add it to the shared
  selector list in the "Pills & tags" section and do not give it its own colours.
- Category tags whose colour matches a chart legend (`.cause-cat-pill`) keep that colour: it is
  data, not decoration.

---

## 7. Text and data

- **Names, not identifiers.** Never show `extrusion_2020` or `'abs_printed'`. Use the catalog
  label, or the helpers in [`web/src/utils/displayText.ts`](../web/src/utils/displayText.ts):
  `humanizeId`, `prettifyUnits`, `prettifyDiagnostic`, `splitBomName`.
- **Real unit glyphs:** `mm³/s`, `mm/s²`, `µm`, `°C`, `×`. Not `mm^3/s`.
- **Do not truncate what the user needs.** Let names wrap; let the less important neighbour
  (a summary tag) give way. Truncate with an ellipsis only as a last resort, and then put the
  full text in a `title`.
- **Severity is written, not only coloured.** Diagnostics carry a "Critical" / "Warning" / "Note"
  label, and critical items come first.
- A solver string may already include a prefix such as "Main limit:". Check before adding one.
- **Charts in a card** are inline SVG drawn with classes whose strokes and fills are tokens
  (`.belt-chart-*` in `analysis.css`), not hex attributes. Size the `viewBox` to the chart's
  rendered width (`useElementWidth` in `BeltSimPanel.tsx`) so tick text is drawn at
  `--fs-xs` instead of being scaled below the 11px floor. Series swatches extend `.psd-swatch`.

---

## 8. Accessibility

These are requirements, not nice-to-haves.

- **Every control has an accessible name.** A `<label htmlFor>` pointing at the control's `id`;
  or the label wraps the control; or an `aria-label`. A label that heads a group of buttons gets
  an `id`, and the group gets `role="group" aria-labelledby`.
- **Ids are unique.** Use the `dp-` / `df-` / `db-` prefix of the file plus a descriptive slug.
  Inside a `.map()`, build the id from the item's key.
- **Tabs** are `role="tablist"` / `role="tab"` with `aria-selected`, a roving `tabIndex`, and
  `onTabListKeyDown` from [`web/src/utils/a11y.ts`](../web/src/utils/a11y.ts).
- **Toggle buttons** set `aria-pressed`. Menu triggers set `aria-haspopup` and `aria-expanded`.
- **Targets are at least 24×24px.** The base styles guarantee this for buttons, selects and
  sliders; do not override `min-height` downward.
- **Focus** uses the single global `:focus-visible` ring. Never set `outline: none` without an
  equivalent replacement.
- **Explanations go in `title`.** The shared `TooltipLayer` shows any `title` on hover, on
  keyboard focus and on tap, and shows a label's `title` when its field is focused. Do not build
  another tooltip.
- **Motion** respects `prefers-reduced-motion` through the global rule. New animations must not
  bypass it.
- **Text contrast** is at least 4.5:1. `--muted` on a card is 5.9:1; do not go dimmer than
  `--muted` for text.
- **Known and accepted:** input borders are 1.2:1 against the card, below the 3:1 guideline for
  control boundaries. This was a deliberate choice for a quieter look. Do not "fix" it in passing.

---

## 9. The 3D viewport

- HUD cards and pill groups float over the canvas with `rgb(var(--inset-rgb) / 0.95)` fills.
- View-mode buttons are `.hud-pill` in a `role="group"`; the active one uses `--accent-strong`.
- Every colour scale has a legend with its units and range. Legends are the one place gradients
  belong.
- Three.js materials take hex numbers, not CSS variables. Those colours live in the viewport
  code and are outside this guide; keep them consistent with the colour roles where they carry
  the same meaning (red for limiting, green for ok).
- Coordinate, disposal and type rules are in `.agents/rules/web-studio.md`.
- Everything drawn belongs to a display layer (`userData.visLayer`: panels, frame, gantry,
  toolhead, bed), or the Display menu's layer buttons cannot hide it. In the viewport component
  use `addLayered(obj, layer)`; in `viewport/proceduralHardware.ts` use `addToLayer(obj, layer)`.
  Z rails, leadscrews, Z belts, Z motors, Z joints and bed arms are in `bed` ("Bed & Z"); the XY
  belts (`viewport/beltPaths.ts`, from `geometry.belt_paths`) are in `gantry`.

---

## 10. Where things go

| You are adding | Put it in |
|---|---|
| A colour, size or radius | Nowhere new. Use a token. |
| Styling for a component | A class in the appropriate partial under `web/src/styles/*.css`, next to related rules. Not an inline `style`. |
| A new kind of pill, card or button | Extend the shared rule in `web/src/styles/*.css`; update this guide. |
| Display clean-up of solver text | `web/src/utils/displayText.ts` |
| Keyboard or ARIA helpers | `web/src/utils/a11y.ts` |
| A new Printer-tab section | A `.section-card` with `data-design-section`, plus an entry in `DESIGN_SECTIONS` |

Inline `style={{…}}` is allowed only for values computed at runtime (a bar's width, a colour
from data). The number of inline style blocks is capped by the check and may only go down.

---

## 11. What the check enforces

`npm run check:style --prefix web` (also the first step of `npm run build`). It fails the build on:

| Rule | Scope |
|---|---|
| `font-size` is a `--fs-*` token or `inherit` | `web/src/**/*.css` |
| `font-weight` is 400, 500, 600 or 700 | `web/src/**/*.css` and inline styles |
| `border-radius` is a radius token, `50%`, or ≤2px | `web/src/**/*.css` |
| `font-family` is `var(--font)`, `var(--font-mono)` or `inherit` | `web/src/**/*.css` |
| No raw hex or `rgb()` colours outside `:root` (white and black excepted) | `web/src/**/*.css` |
| No gradients outside data selectors (`legend-gradient`, `nesting-waste`, `psd-swatch`, `adxl-swatch`, `compare-swatch`, `viewport-wrap`) | `web/src/**/*.css` |
| No dashed borders outside `drop`, `empty`, and `swatch` selectors | `web/src/**/*.css` |
| Inline `fontSize` is at least 11 | `*.tsx` |
| Every `<label>` is tied to a control or a group | `*.tsx` |
| Every `<select>` and `<textarea>` has an `id`, `aria-label`, `aria-labelledby`, or wrapping `<label>` | `*.tsx` |
| Inline `style={{}}` blocks do not exceed the cap | `*.tsx` |
| Every `group.add()` follows a `userData.visLayer` assignment | `viewport/proceduralHardware.ts` |

Data selectors and the inline-style cap are listed at the top of the script. If a rule blocks a
change you believe is right, change this guide and the script together, in the same commit, and
say why. Do not add an exception to get one change through.

**The check cannot see:** whether a colour is used with the right meaning, nested boxes,
truncation, wording, layout at narrow widths, or whether focus order makes sense. Those are the
checklist below.

---

## 12. Checklist before you finish a UI change

1. `npm run build --prefix web` passes (style check, types, bundle).
2. Looked at it in the browser at **1440px and 375px** wide, and at 768px if the layout changed.
3. No new colour, size, radius or weight; no new inline styles.
4. Nothing new is boxed inside a card; no new coloured pill without a meaning.
5. Nothing important is truncated; no raw identifiers or ASCII units on screen.
6. Tabbed through the new controls: each has a name, a visible focus ring and a tooltip if it
   has a `title`.
7. If you added a Printer-tab section, it is in the jump bar.
8. If you changed a rule, this guide and `check-style.mjs` are updated in the same commit.
9. **Flex-direction & header-wrapping safety** (see `docs/CAD_AND_FEA_PITFALLS.md` §5): never use `flex: 1 0 100%` or `flex-basis: 100%` inside a `flex-direction: column` container (where `flex-basis` controls **height**, clipping sibling rows), never nest `.field-row` inside `.field-row`, and ensure every sidebar header pairing a label with status pills has `flex-wrap: wrap`.

The Gantry motor controls expose **Measured motor torque curve** for an optional motor-specific saturation scale in RMS amperes. Selecting a different motor loads that motor’s own curve setting.

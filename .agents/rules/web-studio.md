---
trigger: glob
globs: web/**
---

# Web 3D Studio Rules (`web/`)

1. **Coordinate Frame:** Backend is CAD Z-up `(x, y, z)` mm; Three.js is Y-up. Always convert via `toThree([x, y, z], cx, cy)` -> `((x - cx) * SCALE, z * SCALE, -(y - cy) * SCALE)` (`+X` right, `+Z` up, `+Y` rear).
2. **GPU Memory Hygiene:** Explicitly call `.dispose()` on removed meshes' `geometry` and `material` whenever rebuilding scene groups in `useEffect`.
3. **TypeScript & Build Sync:** Keep `web/src/types.ts` aligned with `src/printsim/api/server.py`. Run `npm run build --prefix web` (style check + `tsc` + `vite build`); never weaken or bypass `web/scripts/check-style.mjs`.
4. **Derived-Metric Warnings:** When a warning/badge triggers on a derived quantity (e.g., peak dynamic belt tension, inertial nozzle flex, plane-removed bed flatness), display the derived value and its component breakdown in the warning text.
5. **Visual System (`docs/STUDIO_STYLE_GUIDE.md`):** Read before editing `web/src/`. Use tokens only (no raw colors, `--fs-*` >= 11px, `--radius-sm`/`--radius`/`--radius-pill`, weights 400–700, no decorative gradients, no static inline `style={{}}`, no bordered boxes inside `.section-card`). Keep every control accessibly named (`<label htmlFor>`/`aria-label`), set `aria-pressed` on toggles, put explanations in `title`, and inspect visual changes at 1440px and 375px wide.

"""Ship public runtime inputs and the native Studio build, excluding Pages caches."""

from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class RuntimeResources(BuildHookInterface):
    def initialize(self, version, build_data):
        # Stage the same files for a direct wheel build and a wheel built from sdist.
        root = Path(self.root)
        prefix = "printsim/_resources/" if self.target_name == "wheel" else ""
        paths = [
            *root.glob("examples/*.yaml"),
            root / "docs/dual_ouroboros_reference_spec.yaml",
            *(root / "data/touchstones" / name for name in (
                "shaper_benchmarks.yaml", "shaper_baseline.json", "shaper_baseline_corexy.json",
                "hotend_flow_benchmarks.yaml", "hotend_flow_baseline.json", "belt_pitch_cell_fea.json",
            )),
        ]
        dist = root / "web/dist"
        if (dist / "index.html").is_file():
            paths.extend(p for p in dist.glob("assets/*") if p.is_file())
            paths.extend(dist / name for name in ("index.html", "favicon.svg", "sw.js", "bfe_v1.glb", "og-preview.png")
                         if (dist / name).is_file())
        for path in paths:
            relative = path.relative_to(root).as_posix()
            if self.target_name == "wheel" or relative.startswith(("web/dist/", "docs/")):
                build_data["force_include"][str(path)] = prefix + relative

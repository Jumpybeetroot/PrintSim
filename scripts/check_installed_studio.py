"""Exercise a built wheel without falling back to checkout resources."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    checkout = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as workdir:
        os.chdir(workdir)
        try:
            from fastapi.testclient import TestClient

            from typer.testing import CliRunner

            from printsim.api.server import create_app
            from printsim.cli import app
            from printsim.engine.signoff import _load_shaper_discrepancy_calibration
            from printsim.kb.calibrate import _default_examples_dir
            from printsim.sil.serval_bench import SERVAL_FLEET_SPECS, _resolve_spec_path
            from printsim.kb.hotend_flow_benchmarks import DEFAULT_FLOW_BASELINE
            from printsim.kb.shaper_benchmarks import default_examples_dir, default_manifest_path
            from printsim.presets import load_presets
            from printsim.resources import RESOURCE_ROOT, SIL_REFERENCE_SPEC, resolve_sil_spec_path

            assert RESOURCE_ROOT.name == "_resources"
            assert _load_shaper_discrepancy_calibration()["physical_machines_n"] > 0
            reference = resolve_sil_spec_path(SIL_REFERENCE_SPEC)
            assert reference == RESOURCE_ROOT / SIL_REFERENCE_SPEC and reference.is_file()
            assert reference.read_bytes() == (checkout / SIL_REFERENCE_SPEC).read_bytes()
            expected = {p.name for p in (checkout / "examples").glob("*.yaml")}
            assert expected == {p.name for p in default_examples_dir().glob("*.yaml")}
            assert _default_examples_dir() == RESOURCE_ROOT / "examples"
            assert all(_resolve_spec_path(path).is_file() for path in SERVAL_FLEET_SPECS)
            assert load_presets()
            assert DEFAULT_FLOW_BASELINE.is_file() and default_manifest_path().is_file()
            assert not (RESOURCE_ROOT / "web/dist/pages-data").exists()
            result = CliRunner().invoke(app, ["sil-replay", "--mode", "record", "--out", "test.npz"])
            assert result.exit_code == 0 and Path("test.npz").is_file(), result.output
            with TestClient(create_app()) as client:
                assert client.get("/").status_code == 200
                assert client.get("/api/catalog").json()["presets"]
                assert client.get("/api/presets/cartesian_bedslinger").status_code == 200
        finally:
            os.chdir(checkout)


if __name__ == "__main__":
    main()

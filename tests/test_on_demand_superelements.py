"""Tests for on-demand hardware superelement fetching and lean GitHub Pages WASM bundling."""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from printsim.cad_assets import registry

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _copy_manifest_only(src_root: Path, dst_root: Path, category: str, asset_id: str, has_se: bool | None) -> Path:
    src_dir = src_root / category / asset_id
    dst_dir = dst_root / category / asset_id
    dst_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    if has_se is not None:
        manifest["has_superelement"] = has_se
    else:
        manifest.pop("has_superelement", None)
    (dst_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return dst_dir


@pytest.fixture
def isolated_remote_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create a temporary ASSETS_ROOT containing manifest-only assets backed by a real .npz source."""
    real_root = registry.ASSETS_ROOT
    se_cat, se_id = "gantry_brackets", "voron_stock_xy_left"
    vis_cat, vis_id = "extruders", "orbiter_v2"
    implicit_cat, implicit_id = "gantry_brackets", "monolith_awd_xy_left"

    assert (real_root / se_cat / se_id / "superelement.npz").is_file()
    assert (real_root / implicit_cat / implicit_id / "superelement.npz").is_file()
    assert (real_root / vis_cat / vis_id / "manifest.json").is_file()

    fake_root = tmp_path / "hardware"
    _copy_manifest_only(real_root, fake_root, se_cat, se_id, has_se=True)
    _copy_manifest_only(real_root, fake_root, implicit_cat, implicit_id, has_se=None)
    _copy_manifest_only(real_root, fake_root, vis_cat, vis_id, has_se=False)

    monkeypatch.setattr(registry, "ASSETS_ROOT", fake_root)
    registry.clear_asset_cache()
    registry.set_superelement_fetcher(None)
    try:
        yield {
            "real_root": real_root,
            "fake_root": fake_root,
            "se": (se_cat, se_id),
            "implicit": (implicit_cat, implicit_id),
            "vis": (vis_cat, vis_id),
        }
    finally:
        registry.set_superelement_fetcher(None)
        registry.clear_asset_cache()


def test_listing_and_manifest_lookup_never_invoke_fetcher(isolated_remote_assets):
    calls: list[tuple[str, str, Path]] = []

    def fetcher(category: str, asset_id: str, npz_path: Path) -> bool:
        calls.append((category, asset_id, npz_path))
        return False

    registry.set_superelement_fetcher(fetcher)
    assert registry.get_superelement_fetcher() is fetcher

    se_cat, se_id = isolated_remote_assets["se"]
    vis_cat, vis_id = isolated_remote_assets["vis"]

    catalog = registry.list_hardware_assets()
    assert calls == []
    assert se_id in catalog[se_cat]
    assert catalog[se_cat][se_id]["has_superelement"] is True
    assert vis_id in catalog[vis_cat]
    assert catalog[vis_cat][vis_id]["has_superelement"] is False

    se_manifest = registry.get_hardware_asset_manifest(se_cat, se_id)
    vis_manifest = registry.get_hardware_asset_manifest(vis_cat, vis_id)
    assert calls == []
    assert se_manifest is not None and se_manifest["has_superelement"] is True
    assert vis_manifest is not None and vis_manifest["has_superelement"] is False


def test_has_hardware_asset_remote_manifests_without_fetching(isolated_remote_assets):
    calls: list[tuple[str, str, Path]] = []

    def fetcher(category: str, asset_id: str, npz_path: Path) -> bool:
        calls.append((category, asset_id, npz_path))
        return False

    se_cat, se_id = isolated_remote_assets["se"]
    imp_cat, imp_id = isolated_remote_assets["implicit"]
    vis_cat, vis_id = isolated_remote_assets["vis"]

    # Without fetcher, missing local .npz means False
    assert registry.has_hardware_asset(se_cat, se_id) is False
    assert registry.has_hardware_asset(imp_cat, imp_id) is False
    assert registry.has_hardware_asset(vis_cat, vis_id) is False

    # With fetcher active, remote-backed manifests return True without calling fetcher
    registry.set_superelement_fetcher(fetcher)
    assert registry.has_hardware_asset(se_cat, se_id) is True
    assert registry.has_hardware_asset(imp_cat, imp_id) is True
    assert registry.has_hardware_asset(vis_cat, vis_id) is False
    assert calls == []


def test_load_superelement_fetches_once_caches_and_matches_local(isolated_remote_assets):
    real_root = isolated_remote_assets["real_root"]
    se_cat, se_id = isolated_remote_assets["se"]
    vis_cat, vis_id = isolated_remote_assets["vis"]

    # Load ground-truth directly from real disk first
    saved_fake_root = registry.ASSETS_ROOT
    registry.ASSETS_ROOT = real_root
    registry.clear_asset_cache()
    local_loaded = registry.load_superelement(se_cat, se_id, material_id="abs_printed")
    assert local_loaded is not None

    # Switch back to manifest-only remote root
    registry.ASSETS_ROOT = saved_fake_root
    registry.clear_asset_cache()

    calls: list[tuple[str, str, Path]] = []

    def fetcher(category: str, asset_id: str, npz_path: Path) -> bool:
        calls.append((category, asset_id, npz_path))
        src_npz = real_root / category / asset_id / "superelement.npz"
        if not src_npz.is_file():
            return False
        shutil.copy2(src_npz, npz_path)
        return True

    registry.set_superelement_fetcher(fetcher)

    # Visual-only asset must not even invoke fetcher
    assert registry.load_superelement(vis_cat, vis_id) is None
    assert calls == []

    # First load triggers fetcher once
    remote_loaded = registry.load_superelement(se_cat, se_id, material_id="abs_printed")
    assert remote_loaded is not None
    assert len(calls) == 1
    assert calls[0][:2] == (se_cat, se_id)

    # Cached in _ASSET_CACHE: subsequent loads do not invoke fetcher again
    remote_loaded_2 = registry.load_superelement(se_cat, se_id, material_id="pet_cf_printed")
    assert remote_loaded_2 is not None
    assert len(calls) == 1

    # Numerical parity with local disk loading
    np.testing.assert_allclose(remote_loaded.K_cb, local_loaded.K_cb, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(remote_loaded.M_cb, local_loaded.M_cb, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(remote_loaded.K_bb, local_loaded.K_bb, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(remote_loaded.port_coords_m, local_loaded.port_coords_m, rtol=0.0, atol=0.0)
    assert remote_loaded.fixed_interface_freqs_hz == local_loaded.fixed_interface_freqs_hz


def test_load_superelement_returns_none_when_fetcher_fails(isolated_remote_assets):
    se_cat, se_id = isolated_remote_assets["se"]
    calls: list[tuple[str, str]] = []

    def failing_fetcher(category: str, asset_id: str, npz_path: Path) -> bool:
        calls.append((category, asset_id))
        return False

    registry.set_superelement_fetcher(failing_fetcher)
    assert registry.load_superelement(se_cat, se_id) is None
    assert calls == [(se_cat, se_id)]


def test_build_wasm_zip_excludes_npz_and_includes_all_monolith_manifests(tmp_path: Path):
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import build_gh_pages_data as bgp

    out_zip = tmp_path / "printsim_wasm.zip"
    file_count, zip_bytes = bgp._build_wasm_zip(out_zip)
    assert file_count > 0
    assert zip_bytes > 0
    # Removing .npz binaries shrinks printsim_wasm.zip from ~9.8 MB to <3.0 MB
    assert zip_bytes < 3_000_000, f"Expected lean wasm zip < 3.0 MB, got {zip_bytes} bytes"

    with zipfile.ZipFile(out_zip, "r") as zf:
        names = zf.namelist()
        npz_entries = [n for n in names if n.endswith(".npz")]
        assert npz_entries == [], f"Found unexpected .npz entries in wasm zip: {npz_entries[:5]}"
        assert not any(n.endswith("/part_recipe.json") for n in names)
        assert "printsim/schema/retail_prices.json" in names
        assert "printsim/engine/shaper_calibration.json" in names
        assert "printsim/wasm_dispatch.py" in names
        assert "printsim/research_cli.py" not in names
        assert not any(n.startswith("printsim/sil/") for n in names)

        monolith_manifests = [
            n
            for n in names
            if n.startswith("printsim/assets/hardware/gantry_brackets/monolith_")
            and n.endswith("/manifest.json")
        ]
        # Ship all 177+ Monolith gantry variant manifests
        assert len(monolith_manifests) >= 177, f"Expected >= 177 monolith manifests, got {len(monolith_manifests)}"
        for mname in monolith_manifests:
            mdata = json.loads(zf.read(mname).decode("utf-8"))
            assert mdata.get("has_superelement") is True, f"{mname} missing has_superelement=True"

        # Visual-only manifest must be tagged has_superelement=False
        vis_manifest_name = "printsim/assets/hardware/extruders/orbiter_v2/manifest.json"
        assert vis_manifest_name in names
        vis_data = json.loads(zf.read(vis_manifest_name).decode("utf-8"))
        assert vis_data.get("has_superelement") is False


def test_copy_hardware_superelements_and_build_hash(tmp_path: Path):
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import build_gh_pages_data as bgp

    dest = tmp_path / "assets"
    npz_count = bgp._copy_hardware_superelements(dest_root=dest)
    expected_count = sum(1 for _ in registry.ASSETS_ROOT.rglob("superelement.npz"))
    assert npz_count == expected_count
    assert npz_count >= 177
    assert (dest / "gantry_brackets" / "monolith_sheet_awd_xy_left_9mm" / "superelement.npz").is_file()

    f1 = tmp_path / "a.bin"
    f2 = tmp_path / "b.json"
    f1.write_bytes(b"zip-bytes")
    f2.write_text('{"ok":true}', encoding="utf-8")
    h1 = bgp._compute_build_hash(f1, f2)
    h2 = bgp._compute_build_hash(f1, f2)
    assert h1 == h2
    assert len(h1) == 16

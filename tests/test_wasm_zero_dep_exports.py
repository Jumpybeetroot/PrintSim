"""Tests for zero-dependency pure-Python/NumPy STL/DXF fallbacks in Pyodide WASM."""

from __future__ import annotations

import io
import json
from pathlib import Path
import struct
import subprocess
import sys

import ezdxf
import numpy as np
import trimesh

from printsim.fea.solid_fem import _voxelize_stl_bytes_numpy, voxelize_stl_bytes
from printsim.fea.topology import TopologyOptResult, _voxel_grid_to_surface_mesh
from printsim.geometry.builder import build_assembly
from printsim.geometry.cad_io import _box_triangles, _triangles_to_binary_stl_bytes
from printsim.geometry.dxf_export import export_panels_dxf_bytes
from printsim.schema import PrinterSpec


def _make_ascii_box_stl(lx: float, ly: float, lz: float) -> bytes:
    """Build a valid ASCII STL for a closed box [0, lx] x [0, ly] x [0, lz]."""
    tris = _box_triangles([lx, ly, lz]) + np.array([lx * 0.5, ly * 0.5, lz * 0.5])[None, None, :]
    lines = ["solid test_box"]
    for tri in tris:
        v0, v1, v2 = tri
        n = np.cross(v1 - v0, v2 - v0)
        norm = float(np.linalg.norm(n))
        if norm > 1e-12:
            n = n / norm
        lines.append(f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
        lines.append("    outer loop")
        for v in (v0, v1, v2):
            lines.append(f"      vertex {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid test_box")
    return ("\n".join(lines) + "\n").encode("ascii")


def test_zero_dep_fallbacks_in_isolated_subprocess_and_roundtrip(tmp_path: Path) -> None:
    """Verify all 4 fallbacks succeed without trimesh/ezdxf and round-trip cleanly."""
    asm_stl_path = tmp_path / "assembly.stl"
    dxf_path = tmp_path / "plates.dxf"
    topo_raw_path = tmp_path / "topo_raw.stl"
    topo_smooth_path = tmp_path / "topo_smooth.stl"
    ascii_box_path = tmp_path / "box_ascii.stl"
    ascii_box_path.write_bytes(_make_ascii_box_stl(60.0, 12.0, 12.0))

    probe = f"""
import json, sys
from pathlib import Path
import numpy as np

sys.modules["trimesh"] = None
sys.modules["ezdxf"] = None

from printsim.schema import PrinterSpec
from printsim.geometry.builder import build_assembly
from printsim.geometry.cad_io import export_assembly_stl
from printsim.geometry.dxf_export import export_panels_dxf_bytes
from printsim.fea.topology import TopologyOptResult, topology_result_to_stl_bytes
from printsim.fea.solid_fem import voxelize_stl_bytes

# 1. Assembly STL export (with both box extrusions and rod profiles)
spec = PrinterSpec.from_yaml(Path("examples/voron_trident_300.yaml"))
asm = build_assembly(spec)
export_assembly_stl(asm, Path({str(asm_stl_path)!r}))

# Also test a spec with cylindrical rod members (delta)
delta_spec = PrinterSpec.from_yaml(Path("examples/delta_racer.yaml"))
delta_asm = build_assembly(delta_spec)
delta_out = Path({str(tmp_path / "delta.stl")!r})
export_assembly_stl(delta_asm, delta_out)

# 2. DXF export (all_plates exercises outer contours, bulges/slots, holes, and text)
dxf_bytes = export_panels_dxf_bytes(spec, part="all_plates")
Path({str(dxf_path)!r}).write_bytes(dxf_bytes)

# 3. Topology-opt STL export (raw + Taubin-smoothed)
grid = np.zeros((10, 6, 4), dtype=bool)
grid[1:9, 1:5, 0:4] = True
grid[4:6, 2:4, 1:3] = False  # internal pocket
topo_res = TopologyOptResult(
    part_name="test_bracket",
    material_id="abs_printed",
    is_fdm_anisotropic=True,
    voxel_size_mm=3.0,
    target_volume_fraction=0.5,
    achieved_volume_fraction=float(grid.mean()),
    penalization=3.0,
    filter_radius_voxels=1.5,
    iterations_run=5,
    baseline_elements=int(grid.size),
    optimized_elements=int(grid.sum()),
    baseline_mass_g=20.0,
    optimized_mass_g=10.0,
    mass_reduction_pct=50.0,
    baseline_compliance_mj=1.0,
    optimized_compliance_mj=1.2,
    baseline_stiffness_n_per_mm=100.0,
    optimized_stiffness_n_per_mm=80.0,
    specific_stiffness_gain_pct=60.0,
    max_displacement_um=10.0,
    max_von_mises_mpa=5.0,
    safety_factor=4.0,
    failure_mode="safe",
    applied_force_n=[0.0, 0.0, -50.0],
    optimized_grid=grid,
    voxel_dims_mm=(3.0, 3.0, 3.0),
)
raw_stl = topology_result_to_stl_bytes(topo_res, smooth_iterations=0)
smooth_stl = topology_result_to_stl_bytes(topo_res, smooth_iterations=4)
Path({str(topo_raw_path)!r}).write_bytes(raw_stl)
Path({str(topo_smooth_path)!r}).write_bytes(smooth_stl)

# 4. STL voxelization (both binary STL from topology export and ASCII box STL)
bin_grid, bin_pitch = voxelize_stl_bytes(raw_stl, file_type="stl", target_max_dim_voxels=16)
asc_grid, asc_pitch = voxelize_stl_bytes(
    Path({str(ascii_box_path)!r}).read_bytes(),
    file_type="stl",
    target_max_dim_voxels=15,
)

print(json.dumps({{
    "delta_stl_bytes": delta_out.stat().st_size,
    "bin_grid_shape": list(bin_grid.shape),
    "bin_solid_count": int(bin_grid.sum()),
    "bin_pitch_mm": float(bin_pitch),
    "asc_grid_shape": list(asc_grid.shape),
    "asc_solid_count": int(asc_grid.sum()),
    "asc_pitch_mm": float(asc_pitch),
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    summary = json.loads(proc.stdout.strip().splitlines()[-1])

    # --- 1. Verify Assembly Binary STL round-trips via trimesh ---
    asm_raw = asm_stl_path.read_bytes()
    assert len(asm_raw) >= 84
    n_tris = struct.unpack_from("<I", asm_raw, 80)[0]
    assert n_tris > 100
    assert len(asm_raw) == 84 + n_tris * 50

    asm_mesh = trimesh.load(io.BytesIO(asm_raw), file_type="stl", force="mesh")
    assert len(asm_mesh.faces) == n_tris
    assert np.all(np.isfinite(asm_mesh.vertices))
    assert np.all(asm_mesh.extents > 200.0)
    assert summary["delta_stl_bytes"] > 84

    delta_mesh = trimesh.load(str(tmp_path / "delta.stl"), force="mesh")
    assert len(delta_mesh.faces) > 100
    assert np.all(delta_mesh.extents > 100.0)

    # --- 2. Verify Pure-Python DXF round-trips cleanly via ezdxf.read() ---
    dxf_text = dxf_path.read_text(encoding="utf-8")
    doc = ezdxf.read(io.StringIO(dxf_text))
    auditor = doc.audit()
    assert len(auditor.errors) == 0, f"DXF audit errors: {auditor.errors}"
    assert doc.header.get("$INSUNITS") == 4

    assert "CUT_OUTER" in doc.layers and doc.layers.get("CUT_OUTER").color == 7
    assert "HOLES" in doc.layers and doc.layers.get("HOLES").color == 1
    assert "ANNOTATIONS" in doc.layers and doc.layers.get("ANNOTATIONS").color == 3

    msp = doc.modelspace()
    lwpolylines = list(msp.query("LWPOLYLINE"))
    circles = list(msp.query("CIRCLE"))
    texts = list(msp.query("TEXT"))
    assert len(lwpolylines) >= 1
    assert all(pl.closed for pl in lwpolylines)
    assert len(circles) >= 1
    assert len(texts) >= 2

    # Compare entity counts against native ezdxf output on the exact same spec
    spec = PrinterSpec.from_yaml(Path("examples/voron_trident_300.yaml"))
    native_doc = ezdxf.read(io.StringIO(export_panels_dxf_bytes(spec, part="all_plates").decode("utf-8")))
    native_msp = native_doc.modelspace()
    assert len(lwpolylines) == len(list(native_msp.query("LWPOLYLINE")))
    assert len(circles) == len(list(native_msp.query("CIRCLE")))
    assert len(texts) == len(list(native_msp.query("TEXT")))

    # Verify bulge (group code 42) round-trips when present in native DXF
    native_bulges = [
        round(pt[4], 4)
        for pl in native_msp.query("LWPOLYLINE")
        for pt in pl.get_points("xyseb")
        if abs(pt[4]) > 1e-6
    ]
    fallback_bulges = [
        round(pt[4], 4)
        for pl in lwpolylines
        for pt in pl.get_points("xyseb")
        if abs(pt[4]) > 1e-6
    ]
    assert len(fallback_bulges) == len(native_bulges)

    # --- 3. Verify Topology Binary STL (raw & smoothed) round-trips via trimesh ---
    raw_mesh = trimesh.load(str(topo_raw_path), force="mesh")
    smooth_mesh = trimesh.load(str(topo_smooth_path), force="mesh")
    assert raw_mesh.is_watertight
    assert smooth_mesh.is_watertight
    assert raw_mesh.volume > 0.0
    assert smooth_mesh.volume > 0.0
    # Taubin smoothing should preserve volume within ~15%
    assert abs(smooth_mesh.volume - raw_mesh.volume) / raw_mesh.volume < 0.15
    assert not np.allclose(raw_mesh.vertices, smooth_mesh.vertices)

    # --- 4. Verify Pure-NumPy STL voxelization results ---
    # ASCII box: 60 x 12 x 12 mm at target_max_dim_voxels=15 -> pitch=4.0 mm, shape=(15, 3, 3)
    assert abs(summary["asc_pitch_mm"] - 4.0) < 1e-6
    assert summary["asc_grid_shape"] == [15, 3, 3]
    assert summary["asc_solid_count"] == 15 * 3 * 3

    # Binary topology STL: 24 x 12 x 12 mm at target_max_dim_voxels=16 -> pitch=1.5 mm, shape=(16, 8, 8)
    assert abs(summary["bin_pitch_mm"] - 1.5) < 1e-6
    assert summary["bin_grid_shape"] == [16, 8, 8]
    assert summary["bin_solid_count"] > 0
    assert summary["bin_solid_count"] < 16 * 8 * 8  # internal cavity preserved


def test_numpy_voxelizer_matches_trimesh_on_solid_box() -> None:
    """Direct sanity check comparing pure-NumPy voxelizer to trimesh on a solid cantilever bar."""
    tris = _box_triangles([60.0, 12.0, 12.0])
    stl_bytes = _triangles_to_binary_stl_bytes(tris)

    grid_tm, pitch_tm = voxelize_stl_bytes(stl_bytes, file_type="stl", target_max_dim_voxels=15)
    grid_np, pitch_np = _voxelize_stl_bytes_numpy(stl_bytes, target_max_dim_voxels=15)

    assert abs(pitch_np - pitch_tm) < 1e-6
    assert grid_np.shape == (15, 3, 3)
    assert int(grid_np.sum()) == 15 * 3 * 3
    assert int(grid_tm.sum()) > 0

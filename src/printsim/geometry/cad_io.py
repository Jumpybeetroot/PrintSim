"""STL / OBJ / GLB / STEP CAD import and procedural assembly mesh export."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import TYPE_CHECKING

import numpy as np

from printsim.geometry.builder import AssemblyModel
from printsim.schema import CustomMeshSpec, get_material

if TYPE_CHECKING:
    import trimesh

_STL_RECORD_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ]
)

_UNIT_BOX_VERTS = np.array(
    [
        [-0.5, -0.5, -0.5],
        [+0.5, -0.5, -0.5],
        [+0.5, +0.5, -0.5],
        [-0.5, +0.5, -0.5],
        [-0.5, -0.5, +0.5],
        [+0.5, -0.5, +0.5],
        [+0.5, +0.5, +0.5],
        [-0.5, +0.5, +0.5],
    ],
    dtype=np.float64,
)

_UNIT_BOX_FACES = np.array(
    [
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [3, 7, 6],
        [3, 6, 2],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ],
    dtype=np.int64,
)


def _triangles_to_binary_stl_bytes(
    triangles: np.ndarray,
    header_text: str = "PrintSim binary STL",
) -> bytes:
    """Serialize an (N, 3, 3) float triangle array to binary STL bytes with outward unit normals."""
    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3):
        raise ValueError(f"Expected triangles of shape (N, 3, 3), got {tris.shape}")
    n = tris.shape[0]
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    normals[valid] /= norms[valid]
    normals[~valid] = 0.0

    header = header_text.encode("ascii", errors="replace")[:80].ljust(80, b"\x00")
    records = np.zeros(n, dtype=_STL_RECORD_DTYPE)
    records["normal"] = normals.astype(np.float32)
    records["v0"] = v0.astype(np.float32)
    records["v1"] = v1.astype(np.float32)
    records["v2"] = v2.astype(np.float32)
    return header + struct.pack("<I", n) + records.tobytes()


def _align_z_to_direction(direction: np.ndarray) -> np.ndarray:
    """Return a 3x3 proper rotation matrix aligning +Z to ``direction``."""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    d = d / d_norm
    dot = float(np.clip(np.dot(z, d), -1.0, 1.0))
    if dot > 1.0 - 1e-9:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-9:
        return np.diag([-1.0, 1.0, -1.0])
    v = np.cross(z, d)
    s = float(np.linalg.norm(v))
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def _box_triangles(extents: tuple[float, float, float] | list[float]) -> np.ndarray:
    """Build outward-wound (12, 3, 3) triangles for an origin-centered box."""
    verts = _UNIT_BOX_VERTS * np.asarray(extents, dtype=np.float64)[None, :]
    return verts[_UNIT_BOX_FACES]


def _cylinder_triangles(radius: float, height: float, sections: int = 16) -> np.ndarray:
    """Build outward-wound (4*sections, 3, 3) triangles for an origin-centered Z cylinder."""
    hz = 0.5 * float(height)
    theta = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    cos_t = np.cos(theta) * float(radius)
    sin_t = np.sin(theta) * float(radius)

    bottom = np.stack([cos_t, sin_t, np.full(sections, -hz)], axis=1)
    top = np.stack([cos_t, sin_t, np.full(sections, +hz)], axis=1)
    bc = np.array([0.0, 0.0, -hz], dtype=np.float64)
    tc = np.array([0.0, 0.0, +hz], dtype=np.float64)

    next_idx = (np.arange(sections) + 1) % sections
    b0 = bottom
    b1 = bottom[next_idx]
    t0 = top
    t1 = top[next_idx]

    side_a = np.stack([b0, b1, t1], axis=1)
    side_b = np.stack([b0, t1, t0], axis=1)
    top_cap = np.stack([np.broadcast_to(tc, t0.shape), t0, t1], axis=1)
    bot_cap = np.stack([np.broadcast_to(bc, b0.shape), b1, b0], axis=1)
    return np.concatenate([side_a, side_b, top_cap, bot_cap], axis=0)


def _build_assembly_stl_bytes_numpy(assembly: AssemblyModel) -> bytes:
    """Pure-NumPy fallback that builds the assembly boxes + cylinders and returns binary STL bytes."""
    tri_chunks: list[np.ndarray] = []
    nmap = assembly.node_map

    for member in assembly.members:
        p0 = nmap[member.start_id].position_m * 1000.0
        p1 = nmap[member.end_id].position_m * 1000.0
        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        if length < 1e-3:
            length = 1.0
        direction = vec / length
        width_mm = member.profile.width_m * 1000.0
        height_mm = member.profile.height_m * 1000.0
        if member.profile.shape == "rod":
            tris = _cylinder_triangles(radius=width_mm * 0.5, height=length, sections=16)
        else:
            tris = _box_triangles([width_mm, height_mm, length])
        rot = _align_z_to_direction(direction)
        mid = 0.5 * (p0 + p1)
        tris = np.einsum("ij,nkj->nki", rot, tris) + mid[None, None, :]
        tri_chunks.append(tris)

    bx, by = assembly.spec.bed.size_mm
    bt = assembly.spec.bed.plate_thickness_mm
    bed_tris = _box_triangles([bx, by, bt])
    bed_offset = assembly.bed_center_m * 1000.0 - np.array([0.0, 0.0, bt * 0.5])
    tri_chunks.append(bed_tris + bed_offset[None, None, :])

    th_node = nmap[assembly.toolhead_node_id]
    ex, ey, ez = assembly.spec.toolhead.envelope_mm
    th_tris = _box_triangles([ex, ey, ez])
    th_offset = th_node.position_m * 1000.0 + np.array([0.0, 0.0, -ez * 0.25])
    tri_chunks.append(th_tris + th_offset[None, None, :])

    all_tris = np.concatenate(tri_chunks, axis=0)
    return _triangles_to_binary_stl_bytes(all_tris, header_text="PrintSim Assembly Binary STL")


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha]


def _beam_mesh(
    p0_mm: np.ndarray,
    p1_mm: np.ndarray,
    width_mm: float,
    height_mm: float,
    shape: str,
    color_hex: str,
) -> trimesh.Trimesh:
    import trimesh

    vec = p1_mm - p0_mm
    length = float(np.linalg.norm(vec))
    if length < 1e-3:
        length = 1.0
    direction = vec / length

    if shape == "rod":
        mesh = trimesh.creation.cylinder(radius=width_mm * 0.5, height=length, sections=16)
    else:
        mesh = trimesh.creation.box(extents=[width_mm, height_mm, length])

    # Align local +Z with beam direction
    z_axis = np.array([0.0, 0.0, 1.0])
    align = trimesh.geometry.align_vectors(z_axis, direction)
    if align is None:
        align = np.eye(4)
        if np.dot(z_axis, direction) < 0:
            align[0, 0] = -1.0
            align[2, 2] = -1.0
    mid = 0.5 * (p0_mm + p1_mm)
    transform = np.eye(4)
    transform[:3, :3] = align[:3, :3]
    transform[:3, 3] = mid
    mesh.apply_transform(transform)
    mesh.visual.face_colors = _hex_to_rgba(color_hex)
    return mesh


def build_trimesh_scene(assembly: AssemblyModel) -> trimesh.Scene:
    """Create a 3D trimesh Scene (units: mm) of the full printer assembly."""
    import trimesh

    scene = trimesh.Scene()
    nmap = assembly.node_map

    for member in assembly.members:
        p0 = nmap[member.start_id].position_m * 1000.0
        p1 = nmap[member.end_id].position_m * 1000.0
        mesh = _beam_mesh(
            p0,
            p1,
            member.profile.width_m * 1000.0,
            member.profile.height_m * 1000.0,
            member.profile.shape,
            member.material.color_hex,
        )
        scene.add_geometry(mesh, node_name=member.id)

    # Print bed plate
    bx, by = assembly.spec.bed.size_mm
    bt = assembly.spec.bed.plate_thickness_mm
    bed_mesh = trimesh.creation.box(extents=[bx, by, bt])
    bed_pos = assembly.bed_center_m * 1000.0
    bed_mesh.apply_translation(bed_pos - np.array([0.0, 0.0, bt * 0.5]))
    bed_mesh.visual.face_colors = _hex_to_rgba("#3b4252")
    scene.add_geometry(bed_mesh, node_name="print_bed")

    # Toolhead bounding volume
    th_node = nmap[assembly.toolhead_node_id]
    ex, ey, ez = assembly.spec.toolhead.envelope_mm
    th_mesh = trimesh.creation.box(extents=[ex, ey, ez])
    th_mesh.apply_translation(th_node.position_m * 1000.0 + np.array([0.0, 0.0, -ez * 0.25]))
    th_mesh.visual.face_colors = _hex_to_rgba("#e63946")
    scene.add_geometry(th_mesh, node_name="toolhead")

    return scene


def export_assembly_stl(assembly: AssemblyModel, output_path: str | Path) -> Path:
    """Export the full printer assembly to an STL (or OBJ/GLB based on extension)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        scene = build_trimesh_scene(assembly)
        combined = scene.to_geometry()
        combined.export(str(out))
    except ImportError:
        if out.suffix.lower() != ".stl":
            raise
        out.write_bytes(_build_assembly_stl_bytes_numpy(assembly))
    return out


def inspect_custom_mesh(mesh_spec: CustomMeshSpec) -> dict:
    """Load an external STL/OBJ (or STEP if build123d is installed) and compute mass properties."""
    path = Path(mesh_spec.file_path)
    if not path.exists():
        raise FileNotFoundError(f"Custom mesh file not found: {path}")

    suffix = path.suffix.lower()
    if suffix in (".step", ".stp"):
        try:
            import build123d as b3d  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "STEP import requires optional CAD extra (`pip install build123d`). "
                "Export your part to STL/OBJ or install build123d."
            ) from exc
        shape = b3d.import_step(str(path))
        bbox = shape.bounding_box()
        vol_mm3 = float(shape.volume)
        mat = get_material(mesh_spec.material)
        mass_g = (
            mesh_spec.override_mass_g
            if mesh_spec.override_mass_g is not None
            else (vol_mm3 * 1e-9) * mat.density_kg_m3 * 1000.0
        )
        return {
            "id": mesh_spec.id,
            "format": "step",
            "volume_mm3": vol_mm3,
            "mass_g": mass_g,
            "bounds_mm": [
                [bbox.min.X, bbox.min.Y, bbox.min.Z],
                [bbox.max.X, bbox.max.Y, bbox.max.Z],
            ],
            "watertight": True,
        }

    import trimesh

    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    vol_mm3 = abs(float(loaded.volume)) if loaded.is_volume else float(np.prod(loaded.extents) * 0.35)
    mat = get_material(mesh_spec.material)
    mass_g = (
        mesh_spec.override_mass_g
        if mesh_spec.override_mass_g is not None
        else (vol_mm3 * 1e-9) * mat.density_kg_m3 * 1000.0
    )
    return {
        "id": mesh_spec.id,
        "format": suffix.lstrip("."),
        "volume_mm3": vol_mm3,
        "mass_g": mass_g,
        "bounds_mm": loaded.bounds.tolist(),
        "extents_mm": loaded.extents.tolist(),
        "watertight": bool(loaded.is_watertight),
    }

"""Parametric build123d CAD geometry helpers for standard 3D-printer cooling fans.

Produces clean, lightweight visual meshes (housing + impeller) in asset mm coordinates so
toolheads whose official STEP assemblies omit fans (e.g. A4T, Dragon Burner) render realistic
2510 / 3010 axial heatsink fans and 4010 radial part-cooling blowers seated accurately in
their CAD mounting pockets.

All builders return ``(housing_trimesh, impeller_trimesh)`` centered at ``(0, 0, 0)`` in mm:
  - Axial fans: airflow axis along ``+Y`` (intake on ``-Y`` front face, exhaust on ``+Y`` rear).
  - 4010 radial blower: thin axis along ``X`` (thickness ``10 mm``), intake on ``+X`` outer face
    (mirrored to ``-X`` when ``mirror_x=True``), discharge pointing straight down ``-Z`` on the
    ``-Y`` front side of the scroll (standard GDSTIME / Sunon 4010 blower footprint).
"""

from __future__ import annotations

import math

import build123d as b3d
import numpy as np
import trimesh


def _solid_to_trimesh(shape: b3d.Shape, deflection: float = 0.25) -> trimesh.Trimesh:
    verts, tris = shape.tessellate(deflection)
    v_arr = np.array([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64)
    f_arr = np.array(tris, dtype=np.int64)
    return trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)


def build_axial_fan_meshes(
    size_mm: float = 25.0,
    thickness_mm: float = 10.0,
    *,
    num_blades: int = 7,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return ``(frame_mesh, impeller_mesh)`` in mm centered at origin; axis along Y."""
    s = float(size_mm)
    t = float(thickness_mm)
    r_bore = 0.44 * s
    r_hub = 0.21 * s
    r_corner = min(2.2, 0.10 * s)
    hole_off = 0.40 * s  # 20 mm for 2510, 24 mm for 3010, 32 mm for 4010
    hole_r = 1.4 if s <= 26.0 else 1.7

    # Frame: square box in X-Z extruded along Y (-t/2 .. +t/2) with bore & 4 corner holes
    with b3d.BuildPart() as frame_bp:
        with b3d.BuildSketch(b3d.Plane.XZ):
            b3d.RectangleRounded(s, s, r_corner)
            b3d.Circle(r_bore, mode=b3d.Mode.SUBTRACT)
            for sx in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    with b3d.Locations((sx * hole_off, sz * hole_off)):
                        b3d.Circle(hole_r, mode=b3d.Mode.SUBTRACT)
        b3d.extrude(amount=0.5 * t, both=True)
        # Rear stator spider (3 struts + rear motor base at +Y rear)
        with b3d.BuildSketch(b3d.Plane.XZ.offset(0.5 * t - 1.2)):
            b3d.Circle(r_hub * 0.92)
            for k in range(3):
                ang = k * 120.0 + 30.0
                with b3d.Locations((0.0, 0.0)):
                    b3d.Rectangle(r_bore * 1.95, max(1.4, 0.055 * s), rotation=ang)
        b3d.extrude(amount=1.2)

    # Impeller: central hub + angled blades centered along Y
    blade_len = max(r_bore - r_hub - 0.6, 2.0)
    blade_w = max(0.28 * t, 2.2)
    blade_thk = max(0.7, 0.025 * s)
    hub_h = 0.72 * t
    with b3d.BuildPart() as imp_bp:
        with b3d.BuildSketch(b3d.Plane.XZ.offset(-0.5 * hub_h)):
            b3d.Circle(r_hub)
        b3d.extrude(amount=hub_h)
        for k in range(num_blades):
            ang = k * (360.0 / num_blades)
            rad = math.radians(ang)
            r_mid = r_hub + 0.48 * blade_len
            cx = r_mid * math.cos(rad)
            cz = r_mid * math.sin(rad)
            blade = b3d.Box(blade_len, blade_w, blade_thk)
            # Tilt blade pitch ~32 deg about radial X axis, then rotate into azimuth ang in X-Z plane
            blade = blade.rotate(b3d.Axis.X, 32.0)
            blade = blade.rotate(b3d.Axis.Y, -ang)
            blade = blade.translate((cx, -0.05 * t, cz))
            b3d.add(blade)

    return _solid_to_trimesh(frame_bp.part, 0.50), _solid_to_trimesh(imp_bp.part, 0.45)


def build_radial_blower_4010_meshes(
    *,
    width_y_mm: float = 40.0,
    height_z_mm: float = 40.0,
    thickness_x_mm: float = 10.0,
    intake_sign_x: float = 1.0,
    discharge_y_sign: float = -1.0,
    num_blades: int = 11,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Return ``(housing_mesh, impeller_mesh)`` in mm for a 4010 radial blower.

    Centered near ``(0, 0, 0)`` in mm:
      - ``X``: thickness ``[-5, +5]`` mm. Intake faces ``+X`` (right blower) or ``-X`` (left blower).
      - ``Y``: ``[-20, +20]`` mm. Discharge nozzle sits on the ``discharge_y_sign`` side (default ``-Y`` front).
      - ``Z``: ``[-20, +20]`` mm. Discharge exits straight down ``-Z`` at ``Z = -20 mm``.
    """
    t = float(thickness_x_mm)
    w = float(width_y_mm)
    h = float(height_z_mm)
    r_scroll = 0.485 * min(w, h)  # 19.4 mm
    r_intake = 0.32 * min(w, h)   # 12.8 mm intake opening
    r_hub = 0.165 * min(w, h)     # 6.6 mm hub
    sx = 1.0 if intake_sign_x >= 0.0 else -1.0
    sy = 1.0 if discharge_y_sign >= 0.0 else -1.0

    # Scroll shell in Y-Z plane extruded along X (-t/2 .. +t/2)
    with b3d.BuildPart() as body_bp:
        with b3d.BuildSketch(b3d.Plane.YZ):
            # Main circular volute
            b3d.Circle(r_scroll)
            # Rectangular discharge snout extending down to Z = -h/2 on the discharge side
            snout_y = sy * (0.5 * w - 13.5)
            with b3d.Locations((snout_y, -0.25 * h)):
                b3d.Rectangle(27.0, 0.5 * h)
            # Upper-front / lower-rear mounting ears inside the 40x40 footprint
            with b3d.Locations((sy * 16.5, 16.5)):
                b3d.Circle(3.2)
            with b3d.Locations((-sy * 16.5, -16.5)):
                b3d.Circle(3.2)
        b3d.extrude(amount=0.5 * t, both=True)

        # Carve intake recess on outer face (sx * +t/2)
        intake_plane = b3d.Plane.YZ.offset(sx * (0.5 * t - 2.6))
        with b3d.BuildSketch(intake_plane):
            b3d.Circle(r_intake)
        b3d.extrude(amount=sx * 3.0, mode=b3d.Mode.SUBTRACT)

        # Carve hollow discharge exit slot on bottom (-Z face)
        with b3d.BuildSketch(b3d.Plane.XY.offset(-0.5 * h)):
            with b3d.Locations((0.0, snout_y)):
                b3d.Rectangle(max(t - 2.4, 5.0), 23.0)
        b3d.extrude(amount=6.0, mode=b3d.Mode.SUBTRACT)

        # Mounting holes through ears
        with b3d.BuildSketch(b3d.Plane.YZ.offset(-0.5 * t - 0.5)):
            with b3d.Locations((sy * 16.5, 16.5)):
                b3d.Circle(1.6)
            with b3d.Locations((-sy * 16.5, -16.5)):
                b3d.Circle(1.6)
        b3d.extrude(amount=t + 1.0, mode=b3d.Mode.SUBTRACT)

    # Radial blower squirrel-cage wheel inside intake recess
    wheel_t = 0.52 * t
    wheel_x = sx * 0.08 * t
    with b3d.BuildPart() as imp_bp:
        with b3d.BuildSketch(b3d.Plane.YZ.offset(wheel_x - 0.5 * wheel_t)):
            b3d.Circle(r_hub)
        b3d.extrude(amount=wheel_t)
        blade_r_mid = 0.5 * (r_hub + r_intake - 0.8)
        blade_r_len = max(r_intake - r_hub - 1.2, 2.5)
        for k in range(num_blades):
            ang = k * (360.0 / num_blades)
            rad = math.radians(ang)
            cy = blade_r_mid * math.cos(rad)
            cz = blade_r_mid * math.sin(rad)
            fin = b3d.Box(wheel_t * 0.9, blade_r_len, 0.9)
            fin = fin.rotate(b3d.Axis.X, ang + 20.0)
            fin = fin.translate((wheel_x, cy, cz))
            b3d.add(fin)

    return _solid_to_trimesh(body_bp.part, 0.55), _solid_to_trimesh(imp_bp.part, 0.45)


def transform_mesh_mm(
    mesh: trimesh.Trimesh,
    *,
    translate_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
) -> trimesh.Trimesh:
    """Apply XYZ Euler rotations (deg) then translation (mm) to a copy of ``mesh``."""
    out = mesh.copy()
    if abs(rx_deg) > 1e-6:
        out.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rx_deg), [1, 0, 0]))
    if abs(ry_deg) > 1e-6:
        out.apply_transform(trimesh.transformations.rotation_matrix(math.radians(ry_deg), [0, 1, 0]))
    if abs(rz_deg) > 1e-6:
        out.apply_transform(trimesh.transformations.rotation_matrix(math.radians(rz_deg), [0, 0, 1]))
    if any(abs(v) > 1e-6 for v in translate_mm):
        out.apply_translation(np.asarray(translate_mm, dtype=np.float64))
    return out

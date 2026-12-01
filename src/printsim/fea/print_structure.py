"""Stiffness of an FDM-printed part from how it is printed: solid skin, sparse infill, layer direction.

A printed part is not a solid block of its filament. The slicer lays ``walls`` perimeters around
every outer and inner surface and ``top_bottom_layers`` solid layers on every up- and down-facing
surface; everything inside is infill at a set density. This module turns those print settings into
an elasticity matrix per finite element, so a baked part needs no blanket "infill and anisotropy"
knockdown factor.

Three physical ingredients, all SI:

1. **Skin thickness** from the print settings (``walls * line_width_m`` sideways,
   ``top_bottom_layers * layer_height_m`` along the build direction), blended by the direction to the
   nearest surface (:func:`skin_thickness_m`).
2. **Skin material**: the filament's transversely isotropic elasticity (stiff in the layer plane,
   softer across layers by ``MaterialSpec.e3_ratio``), turned so its weak axis is the part's build
   direction (:func:`rotate_voigt_stiffness`).
3. **Infill material**: a gyroid lattice, ``E*/E_s = C (rho*/rho_s)^n`` (the Gibson & Ashby form,
   Cellular Solids, 2nd ed., 1997, §5.3, whose textbook bending-dominated values are ``C = 1``,
   ``n = 2``). Compression tests on bare printed PLA gyroid, walls and skins removed, give a lower
   exponent: Bisin et al. (8th EUCASS, 2019, Table 8) fit ``C = 1.00, n = 1.72`` over 8-18 %
   density, and the six points of Bean, Lopez-Anido & Vel (Appl. Sci. 12, 2180, 2022, Table 1),
   22-75 % density (the range printer parts use), fit ``n = 1.69`` with ``C = 0.79`` against the
   same test on their 100 % print. ``C = 0.8, n = 1.7`` is used; at Bisin's densities it sits about
   16 % below his fit. ``C`` is a ratio within one test: against a datasheet tensile modulus instead
   (UltiMaker Tough PLA TDS, 2797 MPa) Bean's blocks give 0.65. A 100 % setting is printed as solid
   layers, not gyroid, so it returns the solid (Bean's 100 % block likewise sits above the infill
   law). Taken from coupon tests, not adjusted to any printer measurement
   (:func:`infill_relative_modulus`).

Voigt order is ``[xx, yy, zz, xy, yz, xz]`` with engineering shear strains, matching
``solid_fem.constitutive_matrix_3d``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from printsim.fea.solid_fem import constitutive_matrix_3d
from printsim.schema.materials import MaterialSpec

# Textbook bending-dominated open cell (Gibson & Ashby), kept for comparison and tests.
GIBSON_ASHBY_OPEN_CELL_COEFFICIENT = 1.0
GIBSON_ASHBY_OPEN_CELL_EXPONENT = 2.0
# Measured bare gyroid infill (Bean et al. 2022, 22-75 % density; exponent also Bisin et al. 2019),
# the law the infill uses. PrintDB: references/materials_mechanics/fff-orthotropic-laminate-infill, 5b.
GYROID_INFILL_COEFFICIENT = 0.8
GYROID_INFILL_EXPONENT = 1.7

_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))


@dataclass(frozen=True)
class PrintSettings:
    """Slicer settings that decide where a printed part is solid and where it is infill."""

    walls: int = 4
    top_bottom_layers: int = 5
    infill_fraction: float = 0.40
    line_width_m: float = 0.45e-3
    layer_height_m: float = 0.20e-3

    @property
    def wall_thickness_m(self) -> float:
        return float(self.walls) * float(self.line_width_m)

    @property
    def top_bottom_thickness_m(self) -> float:
        return float(self.top_bottom_layers) * float(self.layer_height_m)


def infill_relative_modulus(
    infill_fraction: float,
    coefficient: float = GYROID_INFILL_COEFFICIENT,
    exponent: float = GYROID_INFILL_EXPONENT,
) -> float:
    """Return ``E_infill / E_solid`` for gyroid infill at ``infill_fraction`` relative density.

    A fraction of 1 is a solid print (slicers lay solid layers, not gyroid) and returns 1.
    """
    rho = float(np.clip(infill_fraction, 0.0, 1.0))
    if rho >= 1.0:
        return 1.0
    return float(min(1.0, coefficient * rho**exponent))


def skin_thickness_m(cos_to_build_dir: np.ndarray | float, settings: PrintSettings) -> np.ndarray:
    """Solid-skin thickness measured along the direction to the nearest surface.

    ``cos_to_build_dir`` is the cosine between that direction and the build direction: 0 for a
    vertical wall (thickness ``walls * line_width``), 1 for a top or bottom face (thickness
    ``top_bottom_layers * layer_height``). In between the slicer's shell is an ellipse in that angle.
    """
    c2 = np.clip(np.asarray(cos_to_build_dir, dtype=float) ** 2, 0.0, 1.0)
    t_w = max(settings.wall_thickness_m, 1e-9)
    t_tb = max(settings.top_bottom_thickness_m, 1e-9)
    return 1.0 / np.sqrt((1.0 - c2) / t_w**2 + c2 / t_tb**2)


def _rotation_z_to(direction: np.ndarray) -> np.ndarray:
    """Rotation matrix whose third column is ``direction`` (columns are the material axes)."""
    e3 = np.asarray(direction, dtype=float)
    e3 = e3 / max(float(np.linalg.norm(e3)), 1e-12)
    helper = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, e3)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    return np.column_stack([e1, e2, e3])


def rotate_voigt_stiffness(D: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotate a 6x6 Voigt stiffness matrix: ``C'_ijkl = R_ia R_jb R_kc R_ld C_abcd``."""
    C = np.zeros((3, 3, 3, 3), dtype=float)
    for I, (i, j) in enumerate(_VOIGT_PAIRS):
        for J, (k, m) in enumerate(_VOIGT_PAIRS):
            C[i, j, k, m] = C[j, i, k, m] = C[i, j, m, k] = C[j, i, m, k] = D[I, J]
    Cr = np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C, optimize=True)
    out = np.empty((6, 6), dtype=float)
    for I, (i, j) in enumerate(_VOIGT_PAIRS):
        for J, (k, m) in enumerate(_VOIGT_PAIRS):
            out[I, J] = Cr[i, j, k, m]
    return 0.5 * (out + out.T)


def skin_constitutive(mat: MaterialSpec, build_dir: np.ndarray) -> np.ndarray:
    """Elasticity of fully dense printed material with its weak (interlayer) axis along ``build_dir``."""
    D_z = constitutive_matrix_3d(mat, fdm_anisotropic=bool(mat.is_printed_polymer))
    return rotate_voigt_stiffness(D_z, _rotation_z_to(build_dir))


def infill_constitutive(mat: MaterialSpec, settings: PrintSettings) -> np.ndarray:
    """Isotropic elasticity of the infill lattice (gyroid-like: no preferred direction)."""
    D_iso = constitutive_matrix_3d(mat, fdm_anisotropic=False)
    return D_iso * infill_relative_modulus(settings.infill_fraction)


def element_constitutive(
    mat: MaterialSpec,
    build_dir: np.ndarray,
    settings: PrintSettings,
    skin_fraction: np.ndarray,
) -> np.ndarray:
    """Per-element 6x6 elasticity ``(n, 6, 6)`` for elements that are ``skin_fraction`` solid skin.

    An element partly in the skin and partly in the infill is mixed by volume (Voigt bound), which
    is exact when the two carry load side by side, as a wall and the infill behind it do in bending.
    """
    f = np.clip(np.asarray(skin_fraction, dtype=float), 0.0, 1.0)
    D_skin = skin_constitutive(mat, build_dir)
    D_core = infill_constitutive(mat, settings)
    return f[:, None, None] * D_skin[None, :, :] + (1.0 - f)[:, None, None] * D_core[None, :, :]


def element_density(mat: MaterialSpec, settings: PrintSettings, skin_fraction: np.ndarray) -> np.ndarray:
    """Per-element mass density (kg/m^3): solid in the skin, ``infill_fraction`` of solid in the core."""
    f = np.clip(np.asarray(skin_fraction, dtype=float), 0.0, 1.0)
    rho = float(mat.density_kg_m3)
    return rho * (f + (1.0 - f) * float(np.clip(settings.infill_fraction, 0.0, 1.0)))


def skin_fraction_from_surface(
    sample_points_m: np.ndarray,
    surface_points_m: np.ndarray,
    build_dir: np.ndarray,
    settings: PrintSettings,
) -> np.ndarray:
    """Return 1.0 where a point inside the part lies in the solid skin, else 0.0.

    ``surface_points_m`` is a dense sampling of the part's whole surface, holes included (a slicer
    puts perimeters around every hole). A point is skin when its distance to the nearest surface
    point is within the shell thickness for that direction.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(np.asarray(surface_points_m, dtype=float))
    pts = np.asarray(sample_points_m, dtype=float)
    dist, idx = tree.query(pts)
    delta = np.asarray(surface_points_m, dtype=float)[idx] - pts
    b = np.asarray(build_dir, dtype=float)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    cos_b = np.abs(delta @ b) / np.maximum(dist, 1e-12)
    return (dist <= skin_thickness_m(cos_b, settings)).astype(float)


def solid_wall_equivalent_fill(thickness_m: float, settings: PrintSettings) -> float:
    """Mass fill fraction of a flat wall of ``thickness_m`` printed upright (closed-form check value)."""
    t = max(float(thickness_m), 1e-12)
    skin = min(t, 2.0 * settings.wall_thickness_m)
    return float((skin + (t - skin) * settings.infill_fraction) / t)


VORON_DEFAULT_PRINT_SETTINGS = PrintSettings(
    walls=4,
    top_bottom_layers=5,
    infill_fraction=0.40,
    line_width_m=0.40e-3,
    layer_height_m=0.20e-3,
)


def effective_section_ratios(
    thickness_m: float,
    settings: PrintSettings,
    *,
    bending_weight: float = 0.75,
) -> tuple[float, float]:
    """Return ``(k_rel, m_rel)`` relative to a 100% solid section of thickness ``thickness_m``.

    Models a printed section as a sandwich of solid outer skins (blended wall + top/bottom skin
    thickness, clamped to ``0.5 * thickness_m``) around a gyroid infill core governed by
    :func:`infill_relative_modulus`. Strict SI inputs, pure NumPy/math (Pyodide-safe).
    """
    t = max(float(thickness_m), 1e-6)
    t_skin = min(
        0.5 * t,
        0.5 * (float(settings.wall_thickness_m) + float(settings.top_bottom_thickness_m)),
    )
    t_skin = max(0.0, t_skin)
    t_core = max(0.0, t - 2.0 * t_skin)

    rho_c = float(np.clip(settings.infill_fraction, 0.0, 1.0))
    r_c = infill_relative_modulus(rho_c)

    m_rel = (2.0 * t_skin + rho_c * t_core) / t
    k_axial = (2.0 * t_skin + r_c * t_core) / t
    k_bend = 1.0 - (1.0 - r_c) * (t_core / t) ** 3
    bw = float(np.clip(bending_weight, 0.0, 1.0))
    k_rel = bw * k_bend + (1.0 - bw) * k_axial
    return float(k_rel), float(m_rel)


def print_settings_scale_factors(
    target: PrintSettings,
    reference: PrintSettings,
    characteristic_thickness_m: float = 0.008,
    *,
    bending_weight: float = 0.75,
) -> tuple[float, float]:
    """Return ``(scale_k, scale_m)`` scaling from ``reference`` to ``target`` print settings.

    Guaranteed to return exact ``(1.0, 1.0)`` when ``target == reference``.
    """
    if target == reference:
        return 1.0, 1.0
    k_t, m_t = effective_section_ratios(
        characteristic_thickness_m, target, bending_weight=bending_weight
    )
    k_r, m_r = effective_section_ratios(
        characteristic_thickness_m, reference, bending_weight=bending_weight
    )
    return float(k_t / max(k_r, 1e-12)), float(m_t / max(m_r, 1e-12))


def print_settings_from_manifest(manifest: dict[str, Any] | None) -> PrintSettings:
    """Extract reference :class:`PrintSettings` from a baked asset manifest, else Voron default."""
    if not isinstance(manifest, dict):
        return VORON_DEFAULT_PRINT_SETTINGS

    raw = manifest.get("print_settings")
    if not isinstance(raw, dict):
        raw = manifest.get("print_structure")
    if not isinstance(raw, dict):
        return VORON_DEFAULT_PRINT_SETTINGS

    walls = int(raw.get("walls", VORON_DEFAULT_PRINT_SETTINGS.walls))
    top_bottom = int(
        raw.get("top_bottom_layers", VORON_DEFAULT_PRINT_SETTINGS.top_bottom_layers)
    )
    if "infill_fraction" in raw and raw["infill_fraction"] is not None:
        infill_frac = float(raw["infill_fraction"])
    elif "infill_pct" in raw and raw["infill_pct"] is not None:
        infill_frac = float(raw["infill_pct"]) / 100.0
    else:
        infill_frac = VORON_DEFAULT_PRINT_SETTINGS.infill_fraction

    if "line_width_m" in raw and raw["line_width_m"] is not None:
        line_w_m = float(raw["line_width_m"])
    elif "line_width_mm" in raw and raw["line_width_mm"] is not None:
        line_w_m = float(raw["line_width_mm"]) * 1e-3
    else:
        line_w_m = VORON_DEFAULT_PRINT_SETTINGS.line_width_m

    if "layer_height_m" in raw and raw["layer_height_m"] is not None:
        layer_h_m = float(raw["layer_height_m"])
    elif "layer_height_mm" in raw and raw["layer_height_mm"] is not None:
        layer_h_m = float(raw["layer_height_mm"]) * 1e-3
    else:
        layer_h_m = VORON_DEFAULT_PRINT_SETTINGS.layer_height_m

    return PrintSettings(
        walls=max(1, walls),
        top_bottom_layers=max(1, top_bottom),
        infill_fraction=float(np.clip(infill_frac, 0.0, 1.0)),
        line_width_m=max(line_w_m, 1e-4),
        layer_height_m=max(layer_h_m, 1e-5),
    )


__all__ = [
    "GIBSON_ASHBY_OPEN_CELL_COEFFICIENT",
    "GIBSON_ASHBY_OPEN_CELL_EXPONENT",
    "GYROID_INFILL_COEFFICIENT",
    "GYROID_INFILL_EXPONENT",
    "VORON_DEFAULT_PRINT_SETTINGS",
    "PrintSettings",
    "effective_section_ratios",
    "element_constitutive",
    "element_density",
    "infill_constitutive",
    "infill_relative_modulus",
    "print_settings_from_manifest",
    "print_settings_scale_factors",
    "rotate_voigt_stiffness",
    "skin_constitutive",
    "skin_fraction_from_surface",
    "skin_thickness_m",
    "solid_wall_equivalent_fill",
]

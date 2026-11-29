"""A preloaded bolted joint between two finite-element bodies, built from the bolt and its contact patch.

Two bodies bolted together are not fused. They touch only where the bolt clamps them, and that
contact has a finite stiffness. This module provides the pieces to model one bolt explicitly, so an
assembly needs no blanket "bolted seam" factor and no choice between a rigid and a free mounting
face:

1. **Contact patch.** Under the bolt the clamped members are pressed together inside a pressure cone
   (VDI 2230 Part 1, §5.1.2: a cone of about 30 deg half-angle spreading from the bearing face).
   :func:`pressure_cone_radius_m` gives its radius at the interface.
2. **Contact stiffness.** Rough surfaces touch at asperities, and the load they carry grows
   exponentially as they close: ``F = F0 exp(-u / (gamma h_rms))`` with ``h_rms`` the rms roughness
   (first found by Greenwood & Williamson 1966 for exponentially distributed asperities; the form
   and constant used here are Persson's, ``gamma ~ 0.4``, confirmed by the simulations of Akarapu,
   Sharp & Robbins, arXiv:1011.1479, who fit 0.48). The normal stiffness of the contact is therefore
   ``-dF/du = F / (gamma h_rms)``: the clamp load over a fraction of the roughness, whatever the
   patch area. Tangentially, Mindlin (J. Appl. Mech. 16, 1949) gives
   ``k_t / k_n = 2 (1 - nu) / (2 - nu)`` before slip (:func:`contact_patch_stiffness`).
3. **Bolt.** A steel shank acting as a beam between its head and its thread engagement
   (:func:`bolt_beam_stiffness`).

Vibration loads on a toolhead are a few newtons against clamp loads of several hundred, so the
joint never opens or slips and a linear model about the preloaded state applies.

Everything is SI. Local frames have z along the bolt axis.
"""

from __future__ import annotations

import math

import numpy as np

PRESSURE_CONE_HALF_ANGLE_DEG = 30.0
STEEL_YOUNGS_MODULUS_PA = 200.0e9
STEEL_POISSON_RATIO = 0.30
# Nut factor for a lightly lubricated steel thread: F = T / (K d). VDI 2230 / Bickford.
NUT_FACTOR = 0.20
# Interfacial separation scale over rms roughness in F = F0 exp(-u / (gamma h_rms)). Persson's theory
# gives about 0.4 (quoted by Pastewka et al., arXiv:1210.4635, Eq. 1); Akarapu, Sharp & Robbins
# (arXiv:1011.1479, Eq. 2) fit 0.48 +/- 10 % in simulations. The theory value is used, unfitted.
ROUGH_CONTACT_GAMMA = 0.40


def preload_from_torque_n(torque_nm: float, bolt_d_m: float, nut_factor: float = NUT_FACTOR) -> float:
    """Clamp load from tightening torque: ``F = T / (K d)``."""
    return float(torque_nm) / (float(nut_factor) * max(float(bolt_d_m), 1e-6))


def pressure_cone_radius_m(
    bearing_d_m: float,
    clamp_length_m: float,
    half_angle_deg: float = PRESSURE_CONE_HALF_ANGLE_DEG,
) -> float:
    """Radius of the clamped contact zone at a depth ``clamp_length_m`` below the bearing face."""
    return 0.5 * float(bearing_d_m) + max(float(clamp_length_m), 0.0) * math.tan(math.radians(half_angle_deg))


def combined_roughness_m(sigma_a_m: float, sigma_b_m: float) -> float:
    """Rms roughness of two rough surfaces in contact (root sum of squares of each surface's rms)."""
    return math.hypot(float(sigma_a_m), float(sigma_b_m))


def mindlin_tangential_ratio(poisson_ratio: float) -> float:
    """Tangential over normal contact stiffness before slip, ``2 (1 - nu) / (2 - nu)``."""
    nu = float(poisson_ratio)
    return 2.0 * (1.0 - nu) / (2.0 - nu)


def contact_patch_stiffness(
    preload_n: float,
    roughness_m: float,
    poisson_ratio: float,
    outer_radius_m: float,
    inner_radius_m: float = 0.0,
    gamma: float = ROUGH_CONTACT_GAMMA,
) -> np.ndarray:
    """6-DOF stiffness ``diag(k_x, k_y, k_z, k_rx, k_ry, k_rz)`` of one clamped annular contact patch.

    The normal stiffness ``k_z = preload / (gamma * roughness)``, with ``roughness_m`` the combined
    rms roughness of the two faces, is spread uniformly over the annulus, which
    gives the rocking stiffness ``k_z (R^2 + r^2) / 4`` and the twisting stiffness
    ``k_t (R^2 + r^2) / 2`` about the bolt axis.
    """
    k_n = max(float(preload_n), 0.0) / max(float(gamma) * float(roughness_m), 1e-9)
    k_t = mindlin_tangential_ratio(poisson_ratio) * k_n
    r2 = float(outer_radius_m) ** 2 + float(inner_radius_m) ** 2
    return np.diag([k_t, k_t, k_n, 0.25 * k_n * r2, 0.25 * k_n * r2, 0.5 * k_t * r2])


def bolt_beam_stiffness(
    length_m: float,
    diameter_m: float,
    youngs_modulus_pa: float = STEEL_YOUNGS_MODULUS_PA,
    poisson_ratio: float = STEEL_POISSON_RATIO,
    inner_diameter_m: float = 0.0,
) -> np.ndarray:
    """12x12 Euler-Bernoulli beam stiffness of a bolt shank between its head and thread ends.

    With ``inner_diameter_m`` > 0 the section is a tube (a spacer or standoff the screw passes
    through): ``A = pi (D^2 - d^2) / 4``, ``I = pi (D^4 - d^4) / 64``.

    DOF order ``[u1(3), theta1(3), u2(3), theta2(3)]`` in the local frame, z along the bolt.
    """
    L = max(float(length_m), 1e-6)
    d = max(float(diameter_m), 1e-6)
    d_i = min(max(float(inner_diameter_m), 0.0), 0.98 * d)
    E = float(youngs_modulus_pa)
    G = E / (2.0 * (1.0 + float(poisson_ratio)))
    A = 0.25 * math.pi * (d**2 - d_i**2)
    I = math.pi * (d**4 - d_i**4) / 64.0
    J = 2.0 * I
    k_ax, k_tor = E * A / L, G * J / L
    a, b, c, e = 12.0 * E * I / L**3, 6.0 * E * I / L**2, 4.0 * E * I / L, 2.0 * E * I / L

    K = np.zeros((12, 12), dtype=float)
    # axial (z) and torsion (rz)
    for i, j, k in ((2, 8, k_ax), (5, 11, k_tor)):
        K[i, i] = K[j, j] = k
        K[i, j] = K[j, i] = -k
    # bending in the x-z plane: u_x with rotation about y
    ux1, ry1, ux2, ry2 = 0, 4, 6, 10
    K[np.ix_([ux1, ry1, ux2, ry2], [ux1, ry1, ux2, ry2])] += np.array(
        [[a, b, -a, b], [b, c, -b, e], [-a, -b, a, -b], [b, e, -b, c]]
    )
    # bending in the y-z plane: u_y with rotation about x (sign of the coupling flips)
    uy1, rx1, uy2, rx2 = 1, 3, 7, 9
    K[np.ix_([uy1, rx1, uy2, rx2], [uy1, rx1, uy2, rx2])] += np.array(
        [[a, -b, -a, -b], [-b, c, b, e], [-a, b, a, b], [-b, e, b, c]]
    )
    return K


def local_frame(axis: np.ndarray) -> np.ndarray:
    """Rotation matrix ``R`` (3x3) whose columns are the local x, y, z axes, z along ``axis``."""
    z = np.asarray(axis, dtype=float)
    z = z / max(float(np.linalg.norm(z)), 1e-12)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def rotate_6dof_to_global(k_local: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Express a 6x6 (or 12x12) stiffness given in the bolt's local frame in global axes."""
    R = local_frame(axis)
    n = k_local.shape[0] // 3
    T = np.zeros_like(k_local)
    for i in range(n):
        T[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = R
    return T @ k_local @ T.T


__all__ = [
    "NUT_FACTOR",
    "PRESSURE_CONE_HALF_ANGLE_DEG",
    "ROUGH_CONTACT_GAMMA",
    "STEEL_POISSON_RATIO",
    "STEEL_YOUNGS_MODULUS_PA",
    "bolt_beam_stiffness",
    "combined_roughness_m",
    "contact_patch_stiffness",
    "local_frame",
    "mindlin_tangential_ratio",
    "preload_from_torque_n",
    "pressure_cone_radius_m",
    "rotate_6dof_to_global",
]

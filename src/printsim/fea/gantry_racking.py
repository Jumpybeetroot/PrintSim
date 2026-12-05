"""CoreXY gantry racking (beam yaw) from the belt routing: the modes a Y move rings besides the belt mode.

The FE model locks each Y carriage to its rail in Y (a 1e9 N/m spring standing in for the drive; see
`geometry/_builder_gantry.py`), so it cannot have a beam-yaw mode: the two locks hold the beam
square. On a real CoreXY nothing but the belts, the motors and the carriages' own yaw stiffness
holds it, and an off-centre toolhead turns a Y acceleration into a yaw moment. Kalico's AWD handoff
puts that racking mode about 15-35% from the Y belt mode on a 300 mm AWD CoreXY.

This is a rigid-gantry lumped model with the coordinates

    q = [x (toolhead along the beam), y (gantry), theta (beam yaw), s_1 .. s_n (motor belt feed)]

and one spring per belt branch (clamp to drive pulley, `build_corexy_belt_routing_graph_3d`), with the
branch's stretch read off its route: which XY joint it turns at and whether it then runs to the front
or the rear. The left joint moves ``y - a theta`` and the right one ``y + a theta`` (``a`` = half the
distance between the Y runs); the toolhead's Y is ``y + d theta`` (``d`` = its offset from the beam
centre). On 2WD both branches of a belt end on one motor, so a motor feeding belt cannot relieve a
yaw that stretches both; on AWD each branch has its own motor. The Y carriages' yaw stiffness acts
on theta directly. Masses: the drive's moving masses, the gantry's yaw inertia from the FE mass
matrix, and the motors' reflected rotor mass.

CoreXY A/B tension mismatch (`gantry.belt.tension_mismatch_pct`) scales the A and B branches by the
belt stiffness at their own tension, which couples X, Y and yaw. A mismatch of 0 leaves every
branch as the drive model has it. Simulated, not hardware-verified.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from printsim.geometry.builder import AssemblyModel

# Branch route: (X-span sign, joint side, Y-span sign, motor index) per drive mode. The X span runs
# from the toolhead clamp to the XY joint (+1 on the left: the toolhead moving +x lengthens it); the
# Y span runs from the joint to the front (+1: the joint moving +y lengthens it) or the rear (-1).
_ROUTES: dict[str, dict[str, tuple[float, str, float, int]]] = {
    "awd": {
        "A1": (+1.0, "l", -1.0, 0),  # clamp_l -> xy_lr -> drive_rl (Upper)
        "A2": (-1.0, "r", +1.0, 1),  # clamp_r -> xy_rf -> drive_fr (Upper)
        "B1": (-1.0, "r", -1.0, 2),  # clamp_r -> xy_rr -> drive_rr (Lower)
        "B2": (+1.0, "l", +1.0, 3),  # clamp_l -> xy_lf -> drive_fl (Lower)
    },
    "2wd": {
        "A1": (-1.0, "r", +1.0, 0),  # clamp_r -> xy_rf -> corner_fr -> drive_rr
        "A2": (+1.0, "l", -1.0, 0),  # clamp_l -> xy_lr -> corner_rl -> drive_rr
        "B1": (+1.0, "l", +1.0, 1),  # clamp_l -> xy_lf -> corner_fl -> drive_rl
        "B2": (-1.0, "r", -1.0, 1),  # clamp_r -> xy_rr -> corner_rr -> drive_rl
    },
}
# On 2WD a motor feeds one branch of its belt and takes from the other.
_MOTOR_SIGN_2WD: dict[str, float] = {"A1": -1.0, "A2": +1.0, "B1": -1.0, "B2": +1.0}
MODE_WINDOW = 0.5  # report modes within +/-50% of the axis mode


def mismatch_branch_scales(assembly: AssemblyModel) -> tuple[float, float]:
    """Belt A and belt B stiffness relative to the matched belt at the mean tension.

    ``(1, 1)`` without a mismatch (or off CoreXY), so nothing changes then.
    """
    spec = assembly.spec
    p = float(spec.effective_belt_tension_mismatch_pct)
    if spec.architecture != "corexy" or p <= 0.0:
        return 1.0, 1.0
    from printsim.fea.components import operating_belt
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    def k_at(scale: float) -> float:
        belt = operating_belt(spec, scale)
        return float(compute_drive_stiffness_details_n_per_m(assembly, "X", belt_override=belt)["k_belt_subsystem_n_m"])

    k0 = max(k_at(1.0), 1e-9)
    return k_at(1.0 + p / 200.0) / k0, k_at(1.0 - p / 200.0) / k0


def gantry_yaw_inertia_kg_m2(assembly: AssemblyModel) -> tuple[float, float, float]:
    """(yaw inertia without the toolhead, gantry Y mass, toolhead mass) of the moving gantry.

    From the FE mass matrix over the moving gantry and toolhead nodes, about the beam centre at the
    base toolhead position, less the toolhead's own ``m d^2`` there.
    """
    from printsim.fea.beam3d import shared_global_system

    system = shared_global_system(assembly)
    m_full = system.M
    node_idx = system.node_idx
    # Nodes that move with the gantry in Y: the Y carriages, the X beam and the toolhead
    moving = [
        n.id
        for n in assembly.nodes
        if n.id in node_idx
        and (n.id.startswith(("y_car_", "x_beam_")) or n.id in getattr(assembly, "gantry_node_ids", ()))
    ]
    th_ids = [
        nid
        for nid in (
            assembly.toolhead_node_id,
            assembly.toolhead_cog_node_id,
            assembly.nozzle_node_id,
            getattr(assembly, "toolhead_mount_base_node_id", None),
        )
        if nid and nid in node_idx and nid not in moving
    ]
    nodes = {n.id: n for n in assembly.nodes}
    xs = [float(nodes[n].position_m[0]) for n in moving if n.startswith(("y_car_", "x_beam_"))]
    x_c = 0.5 * (min(xs) + max(xs)) if xs else float(nodes[assembly.toolhead_node_id].position_m[0])
    y_c = float(nodes[assembly.toolhead_node_id].position_m[1])
    n_dof = m_full.shape[0]
    r_theta = np.zeros(n_dof)
    r_y = np.zeros(n_dof)
    r_y_th = np.zeros(n_dof)
    for nid in moving + th_ids:
        i = node_idx[nid]
        p = nodes[nid].position_m
        r_theta[6 * i + 0] = -(float(p[1]) - y_c)
        r_theta[6 * i + 1] = float(p[0]) - x_c
        r_theta[6 * i + 5] = 1.0
        r_y[6 * i + 1] = 1.0
        if nid in th_ids:
            r_y_th[6 * i + 1] = 1.0
    i_total = float(r_theta @ m_full @ r_theta)
    m_th = max(float(r_y_th @ m_full @ r_y_th), float(assembly.toolhead_moving_mass_kg))
    d_base = float(nodes[assembly.toolhead_node_id].position_m[0]) - x_c
    return max(i_total - m_th * d_base * d_base, 1e-6), float(r_y @ m_full @ r_y), m_th


def xy_joint_x_m(assembly: AssemblyModel) -> tuple[float, float]:
    """X of the left and right Y belt runs at the XY joints (the routing graph's; independent of position)."""
    from printsim.geometry._builder_gantry import build_corexy_belt_routing_graph_3d

    graph = build_corexy_belt_routing_graph_3d(assembly, include_stock_comparison=False)
    x_l = min(float(p.position_m[0]) for p in graph.pulleys.values() if p.station == "xy_l")
    x_r = max(float(p.position_m[0]) for p in graph.pulleys.values() if p.station == "xy_r")
    return x_l, x_r


def structural_yaw_compliance_rad_per_nm(assembly: AssemblyModel) -> float:
    """Beam yaw per unit moment from the FE with the Y carriages held (rad / (N m)).

    A unit couple (+-1 / (2 a) N in Y at the two beam ends) loads the XY joints, the beam and the
    carriage springs; the FE holds the carriages in Y, so the rotation it returns is the structure's
    own yaw flexibility, which sits in series with the belts and the carriages' yaw stiffness.
    0 when the beam-end nodes are not in the model.
    """
    from printsim.fea.beam3d import shared_global_system

    system = shared_global_system(assembly)
    node_idx = system.node_idx
    ends = [nid for nid in ("x_beam_l", "x_beam_r") if nid in node_idx]
    if len(ends) != 2:
        ends = [nid for nid in ("y_car_l", "y_car_r") if nid in node_idx]
    if len(ends) != 2:
        return 0.0
    nodes = {n.id: n for n in assembly.nodes}
    span = abs(float(nodes[ends[1]].position_m[0]) - float(nodes[ends[0]].position_m[0]))
    if span <= 1e-6:
        return 0.0
    free = system.free_dofs
    pos = {dof: k for k, dof in enumerate(free)}
    dof_l, dof_r = 6 * node_idx[ends[0]] + 1, 6 * node_idx[ends[1]] + 1
    if dof_l not in pos or dof_r not in pos:
        return 0.0
    f = np.zeros(len(free))
    f[pos[dof_l]] = -1.0 / span
    f[pos[dof_r]] = +1.0 / span
    u = system.reduced_stiffness_lu().solve(f)
    return max(0.0, float(u[pos[dof_r]] - u[pos[dof_l]]) / span)


def _carriage_yaw_stiffness_nm_rad(assembly: AssemblyModel) -> float:
    """Sum of the Y carriages' stiffness against rotation about Z (N m/rad)."""
    total = 0.0
    for sp in assembly.fastener_springs:
        if sp.bay == "y_carriage" and getattr(sp, "k_diag_6dof", None):
            total += float(sp.k_diag_6dof[5])
    return total


def corexy_gantry_modes(
    assembly: AssemblyModel,
    u_rel: float,
    v_rel: float,
    *,
    branch_scales: tuple[float, float] | None = None,
    inertia: tuple[float, float, float] | None = None,
    yaw_compliance: float | None = None,
    joint_x: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    """Rigid-gantry modes at toolhead position ``(u_rel, v_rel)`` (CoreXY only, else ``None``).

    Returns per axis the axis mode (the one with the largest toolhead response to that axis'
    inertial load) and every other mode within ``MODE_WINDOW``, each with its frequency relative to
    the axis mode and its peak toolhead acceleration in that axis' direction relative to the axis
    mode's (equal damping), and a label from the coordinate holding most of its kinetic energy.
    """
    spec = assembly.spec
    if spec.architecture != "corexy":
        return None
    from printsim.fea.mechatronics import _xy_coordinates_m
    from printsim.fea.modal import _foc_motor_stiffness_multiplier
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    mode = "awd" if spec.gantry.drive_mode == "awd" else "2wd"
    det = compute_drive_stiffness_details_n_per_m(assembly, "X", u_rel=u_rel, v_rel=v_rel)
    k_branch = dict(det.get("branch_k_by_id_n_m") or {})
    if set(k_branch) != {"A1", "A2", "B1", "B2"}:
        return None
    if branch_scales is None:
        from printsim.fea.mechatronics import _mismatch_scales_cached

        branch_scales = _mismatch_scales_cached(assembly)
    s_a, s_b = branch_scales
    for bid in k_branch:
        k_branch[bid] *= s_a if bid[0] == "A" else s_b
    # Structure between the pulleys (FE belt path) in series, shared equally by the four branches
    k_struct = max(float(det["k_bracket_n_m"]), 1.0)
    k_eff = {b: 1.0 / (1.0 / max(k, 1.0) + 4.0 / k_struct) for b, k in k_branch.items()}

    x_l, x_r = joint_x if joint_x is not None else xy_joint_x_m(assembly)
    a = 0.5 * (x_r - x_l)
    x_th, _, _, _ = _xy_coordinates_m(assembly, u_rel, v_rel)
    d = x_th - 0.5 * (x_l + x_r)

    n_motor = 4 if mode == "awd" else 2
    n = 3 + n_motor
    # One extra, massless coordinate: the yaw of the XY joints and carriages, where the belts and the
    # rails act. The beam (and its inertia) follows through the FE's own yaw flexibility, a series
    # spring that is condensed out below.
    c_yaw = structural_yaw_compliance_rad_per_nm(assembly) if yaw_compliance is None else yaw_compliance
    i_att = n
    k_aug = np.zeros((n + 1, n + 1))
    for bid, (sx, side, sy, motor) in _ROUTES[mode].items():
        g = np.zeros(n + 1)
        g[0] = sx
        g[1] = sy
        g[i_att] = sy * (-a if side == "l" else a)
        g[3 + motor] = -1.0 if mode == "awd" else _MOTOR_SIGN_2WD[bid]
        k_aug += k_eff[bid] * np.outer(g, g)
    r_p = float(spec.gantry.belt.pitch_radius_m)
    k_motor = float(det["k_motor_axis_n_m"]) / (4.0 if mode == "awd" else 2.0)
    k_motor *= _foc_motor_stiffness_multiplier(assembly)
    for j in range(n_motor):
        k_aug[3 + j, 3 + j] += k_motor
    k_aug[i_att, i_att] += _carriage_yaw_stiffness_nm_rad(assembly)
    k_s = 1.0 / c_yaw if c_yaw > 0.0 else 1e12  # rigid beam when the FE has no beam-end nodes
    k_aug[2, 2] += k_s
    k_aug[i_att, i_att] += k_s
    k_aug[2, i_att] -= k_s
    k_aug[i_att, 2] -= k_s
    # Static condensation of the massless attachment coordinate
    k_ab = k_aug[:n, i_att]
    k_mat = k_aug[:n, :n] - np.outer(k_ab, k_ab) / k_aug[i_att, i_att]

    i_g, _, m_th = inertia or gantry_yaw_inertia_kg_m2(assembly)
    m_x = max(float(assembly.x_moving_mass_kg), 1e-3)
    m_y = max(float(assembly.y_moving_mass_kg), m_x)
    m_rot = float(spec.kinematics.xy_stepper.rotor_inertia_kg_m2) / max(r_p * r_p, 1e-12)
    m_mat = np.zeros((n, n))
    m_mat[0, 0] = m_x
    m_mat[1, 1] = m_y
    m_mat[1, 2] = m_mat[2, 1] = m_th * d
    m_mat[2, 2] = i_g + m_th * d * d
    for j in range(n_motor):
        m_mat[3 + j, 3 + j] = max(m_rot, 1e-6)

    # Generalized eigenproblem via Cholesky of M
    l_inv = np.linalg.inv(np.linalg.cholesky(m_mat))
    lam, vec = np.linalg.eigh(l_inv @ k_mat @ l_inv.T)
    phi = l_inv.T @ vec  # mass-normalized
    freqs = np.sqrt(np.maximum(lam, 0.0)) / (2.0 * math.pi)

    def rigid(motion: np.ndarray) -> np.ndarray:
        """Motion of the motors that leaves every branch unstretched (least squares)."""
        g_rows = []
        for bid, (sx, side, sy, motor) in _ROUTES[mode].items():
            g = np.zeros(n)
            g[0], g[1], g[2] = sx, sy, sy * (-a if side == "l" else a)
            g[3 + motor] = -1.0 if mode == "awd" else _MOTOR_SIGN_2WD[bid]
            g_rows.append(g)
        g_mat = np.array(g_rows)
        s, *_ = np.linalg.lstsq(g_mat[:, 3:], -g_mat[:, :3] @ motion, rcond=None)
        return np.concatenate([motion, s])

    yaw_ke = np.array(
        [abs(phi[2, j]) ** 2 * m_mat[2, 2] / max(float(phi[:, j] @ m_mat @ phi[:, j]), 1e-30) for j in range(n)]
    )
    j_yaw = int(np.argmax(yaw_ke))

    def axis_modes(r: np.ndarray, out: np.ndarray) -> dict[str, Any]:
        force = m_mat @ r
        residues = (out @ phi) * (phi.T @ force)
        j_axis = int(np.argmax(np.abs(residues)))
        f_axis = float(freqs[j_axis])
        racking = {
            "freq_ratio": float(freqs[j_yaw] / f_axis),
            "toolhead_share": float(abs(residues[j_yaw]) / max(abs(residues[j_axis]), 1e-30)),
            # Signed: the two-mode share follows from it (kalico_second_mode.share_from_residue_ratio)
            "residue_ratio": float(residues[j_yaw] / (residues[j_axis] if abs(residues[j_axis]) > 1e-30 else 1e-30)),
            "in_window": bool(j_yaw != j_axis and abs(freqs[j_yaw] / f_axis - 1.0) <= MODE_WINDOW),
        }
        rows = []
        for j in range(n):
            if j == j_axis or freqs[j] <= 0.0 or abs(freqs[j] / f_axis - 1.0) > MODE_WINDOW:
                continue
            ke = np.abs(phi[:, j] * (m_mat @ phi[:, j]))
            share = ke / max(float(ke.sum()), 1e-30)
            coord = int(np.argmax(share[:3])) if share[:3].sum() >= share[3:].sum() else 3
            label = {
                0: "Toolhead along the beam (X) on the belts",
                1: "Gantry on the belts (Y)",
                2: "Gantry racking (beam yaw)",
                3: "Motor rotors against the belts",
            }[coord]
            rows.append(
                {
                    "freq_ratio": float(freqs[j] / f_axis),
                    "label": label,
                    "toolhead_share": float(abs(residues[j]) / max(abs(residues[j_axis]), 1e-30)),
                    "yaw_ke_share": float(share[2]),
                }
            )
        return {"axis_freq_hz": f_axis, "modes": rows, "racking": racking}

    out_x = np.zeros(n)
    out_x[0] = 1.0
    out_y = np.zeros(n)
    out_y[1] = 1.0
    out_y[2] = d
    rx = np.zeros(3)
    rx[0] = 1.0
    ry = np.zeros(3)
    ry[1] = 1.0
    return {
        "u_rel": float(u_rel),
        "v_rel": float(v_rel),
        "toolhead_offset_mm": round(1e3 * d, 1),
        "racking_freq_hz": float(freqs[j_yaw]),
        "structural_yaw_compliance_rad_per_nm": float(c_yaw),
        "x": axis_modes(rigid(rx), out_x),
        "y": axis_modes(rigid(ry), out_y),
        "branch_scales": (float(s_a), float(s_b)),
    }


# ---------------------------------------------------------------------------------------------
# The modes the toolhead sees, by bed position
# ---------------------------------------------------------------------------------------------

# Positions the FE mode list is solved at: bed centre and both X edges (toolhead at the grid's
# outer columns), at mid Y.
SCAN_POSITIONS: tuple[tuple[str, float, float], ...] = (
    ("centre", 0.5, 0.5),
    ("x_left", 0.05, 0.5),
    ("x_right", 0.95, 0.5),
)


def _grid_freq(workspace_frf: Any, axis: str, u: float, v: float) -> float | None:
    if workspace_frf is None:
        return None
    grid = workspace_frf.freq_x_grid_hz if axis == "x" else workspace_frf.freq_y_grid_hz
    us, vs = list(workspace_frf.u_coords), list(workspace_frf.v_coords)
    col = min(range(len(us)), key=lambda i: abs(us[i] - u))
    row = min(range(len(vs)), key=lambda i: abs(vs[i] - v))
    return float(grid[row][col])


def second_mode_verdict(modes: list[dict[str, Any]]) -> dict[str, Any]:
    """Worst mode against the second-mode test: within 35% and above 15% of the axis mode's amplitude."""
    from printsim.fea.kalico_features import SECOND_MODE_AMPLITUDE_SHARE, SECOND_MODE_NEAR_FRACTION

    near = [m for m in modes if abs(m["freq_ratio"] - 1.0) <= SECOND_MODE_NEAR_FRACTION]
    worst = max(near, key=lambda m: m["toolhead_share"], default=None)
    fails = worst is not None and worst["toolhead_share"] > SECOND_MODE_AMPLITUDE_SHARE
    return {
        "passes": not fails,
        "worst_mode": worst,
        "rule": (
            f"fails when another mode within {100 * SECOND_MODE_NEAR_FRACTION:.0f}% of the axis mode rings above "
            f"{100 * SECOND_MODE_AMPLITUDE_SHARE:.0f}% of its peak toolhead acceleration"
        ),
    }


def _mode_damping_ratio(mode: Any, fallback_zeta: float) -> float:
    """Return a mode's own positive damping ratio if present, else ``fallback_zeta``."""
    raw = mode.get("damping_ratio") if isinstance(mode, dict) else getattr(mode, "damping_ratio", None)
    if raw is not None:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 0.0
        if math.isfinite(val) and val > 0.0:
            return max(val, 1e-3)
    return max(float(fallback_zeta), 1e-3)


def _structural_axis_mode_rows(
    fe_modes: Any,
    rec: Any,
    fe_zeta: float,
    axis: str,
    f_axis_hz: float,
    window: float = MODE_WINDOW,
) -> list[dict[str, Any]]:
    """Structural mode shares relative to the axis mode, honoring per-mode ``damping_ratio``."""
    if rec is None or rec.effective_freq_hz <= 0.0 or rec.moving_mass_kg <= 0.0:
        return []
    f_axis = float(f_axis_hz) if f_axis_hz else float(rec.effective_freq_hz)
    zeta_axis = max(float(rec.damping_ratio), 1e-3)
    idx = 0 if axis.upper() == "X" else 1
    out: list[dict[str, Any]] = []
    for m in fe_modes:
        freq_hz = float(m["frequency_hz"]) if isinstance(m, dict) else float(m.frequency_hz)
        if freq_hz <= 0.0 or abs(freq_hz - f_axis) > window * f_axis:
            continue
        zeta_k = _mode_damping_ratio(m, fe_zeta)
        scale = float(rec.moving_mass_kg) * zeta_axis / zeta_k
        acc_th = m.get("accelerance_toolhead_xy", (0.0, 0.0)) if isinstance(m, dict) else m.accelerance_toolhead_xy
        acc_noz = m.get("accelerance_nozzle_xy", (0.0, 0.0)) if isinstance(m, dict) else m.accelerance_nozzle_xy
        label = str(m.get("mode_label", "")) if isinstance(m, dict) else m.mode_label
        out.append(
            {
                "freq_hz": round(freq_hz, 2),
                "freq_ratio": freq_hz / f_axis,
                "label": label,
                "source": "structure",
                "damping_ratio": round(zeta_k, 5),
                "toolhead_share": round(scale * float(acc_th[idx]), 4),
                "nozzle_share": round(scale * float(acc_noz[idx]), 4),
            }
        )
    return out


def _nozzle_second_mode(
    axis: str, f_axis: float, rec: Any, fe_modes: Any, fe_zeta: float, racking: dict[str, Any] | None
) -> dict[str, Any]:
    """Kalico's two-mode share at the nozzle for one axis at one position (`kalico_second_mode`).

    Candidates: every FE mode up to 2.2x the axis mode with its participation in the nozzle's motion
    (each mode's own MSE ``damping_ratio`` when positive, falling back to ``fe_zeta``), and on CoreXY
    the gantry-racking mode of the belt model (the belt mode's damping ratio).
    """
    from printsim.fea.kalico_second_mode import SECOND_MODE_MAX_RATIO, nozzle_second_mode, share_from_residue_ratio

    idx = 0 if axis == "x" else 1
    zeta_axis = max(float(rec.damping_ratio), 1e-3)
    zeta_fe = max(float(fe_zeta), 1e-3)
    candidates: list[dict[str, Any]] = []
    top = 0.0
    for m in fe_modes:
        freq_hz = float(m["frequency_hz"]) if isinstance(m, dict) else float(m.frequency_hz)
        if freq_hz > top:
            top = freq_hz
        if freq_hz <= 0.0:
            continue
        noz_xy = m.get("nozzle_participation_xy", (0.0, 0.0)) if isinstance(m, dict) else m.nozzle_participation_xy
        label = str(m.get("mode_label", "")) if isinstance(m, dict) else m.mode_label
        candidates.append(
            {
                "freq_hz": freq_hz,
                "zeta": _mode_damping_ratio(m, zeta_fe),
                "share": float(noz_xy[idx]),
                "label": label,
                "source": "structure",
            }
        )
    if racking is not None and racking.get("freq_ratio", 0.0) > 1.0:
        candidates.append(
            {
                "freq_hz": float(racking["freq_ratio"]) * f_axis,
                "zeta": zeta_axis,
                "share": share_from_residue_ratio(float(racking["residue_ratio"]), float(racking["freq_ratio"])),
                "label": "Gantry racking (beam yaw)",
                "source": "gantry_belts",
            }
        )
    out = nozzle_second_mode(f_axis, zeta_axis, candidates)
    out["fe_modes_up_to_hz"] = round(top, 1)
    out["searched_to_hz"] = round(SECOND_MODE_MAX_RATIO * f_axis, 1)
    out["covers_window"] = bool(top >= SECOND_MODE_MAX_RATIO * f_axis)
    return out


def scan_axis_modes_by_position(
    assembly: AssemblyModel,
    modal_fea: Any,
    workspace_frf: Any = None,
    *,
    panel_mesh_n: int = 2,
) -> dict[str, Any]:
    """Per axis and bed position: the axis mode and the other modes the toolhead sees within 50% of it.

    FE modes at bed centre (the main solve) and both X edges (`solve_modal_fea(..., modes_only=True)`
    on the assembly rebuilt there), with their peak toolhead acceleration relative to the axis mode
    (`modal.axis_mode_amplitudes`); on CoreXY the rigid-gantry belt modes (`corexy_gantry_modes`) at
    the same positions and over the whole workspace grid, so racking shows where it grows. The axis
    mode's frequency at a position is the workspace map's. Simulated, not hardware-verified.
    """
    from printsim.fea.mechatronics import _mismatch_scales_cached
    from printsim.fea.modal import axis_mode_amplitudes, solve_modal_fea
    from printsim.geometry.builder import build_assembly

    spec = assembly.spec
    is_corexy = spec.architecture == "corexy"
    inertia = gantry_yaw_inertia_kg_m2(assembly) if is_corexy else None
    yaw_c = structural_yaw_compliance_rad_per_nm(assembly) if is_corexy else None
    joint_x = xy_joint_x_m(assembly) if is_corexy else None
    recs = {"x": modal_fea.shaper_x, "y": modal_fea.shaper_y}

    positions: list[dict[str, Any]] = []
    for name, u, v in SCAN_POSITIONS:
        if name == "centre":
            fe_modes = modal_fea.modes
            fe_zeta = float(modal_fea.structural_psd_damping_ratio or modal_fea.frame_damping_ratio)
        else:
            # Same panel mesh as the main solve: a coarser one relabels frame modes between positions
            asm_p = build_assembly(spec, toolhead_rel_pos=(u, v, 0.5), panel_mesh_n=panel_mesh_n)
            mo = solve_modal_fea(asm_p, include_adxl_diagnostic=False, modes_only=True)
            fe_modes = mo.modes
            fe_zeta = float(mo.structural_psd_damping_ratio or mo.frame_damping_ratio)
        lumped = corexy_gantry_modes(assembly, u, v, inertia=inertia, yaw_compliance=yaw_c, joint_x=joint_x) if is_corexy else None
        entry: dict[str, Any] = {"position": name, "u_rel": u, "v_rel": v}
        for axis in ("x", "y"):
            rec = recs[axis]
            if rec is None:
                entry[axis] = None
                continue
            f_axis = _grid_freq(workspace_frf, axis, u, v) or float(rec.effective_freq_hz)
            rows = _structural_axis_mode_rows(fe_modes, rec, fe_zeta, axis.upper(), f_axis)
            for m in axis_mode_amplitudes([], rec, fe_zeta, axis.upper(), f_axis_hz=f_axis):
                rows.append(dict(m, freq_ratio=float(m["freq_hz"]) / f_axis))
            racking = None
            if lumped is not None:
                for m in lumped[axis]["modes"]:
                    rows.append(
                        {
                            "freq_hz": round(m["freq_ratio"] * f_axis, 2),
                            "freq_ratio": m["freq_ratio"],
                            "label": m["label"],
                            "source": "gantry_belts",
                            "toolhead_share": round(m["toolhead_share"], 4),
                            "nozzle_share": round(m["toolhead_share"], 4),
                        }
                    )
                rk = lumped[axis]["racking"]
                racking = {
                    "freq_hz": round(rk["freq_ratio"] * f_axis, 1),
                    "freq_ratio": round(rk["freq_ratio"], 3),
                    "toolhead_share": round(rk["toolhead_share"], 4),
                    "within_50pct": rk["in_window"],
                    "toolhead_offset_mm": lumped["toolhead_offset_mm"],
                }
            rows.sort(key=lambda m: m["freq_hz"])
            for m in rows:
                m["freq_ratio"] = round(m["freq_ratio"], 3)
            entry[axis] = {
                "axis_freq_hz": round(f_axis, 2),
                "modes": rows,
                "racking": racking,
                "verdict": second_mode_verdict(rows),
                "second_mode_nozzle": _nozzle_second_mode(
                    axis, f_axis, rec, fe_modes, fe_zeta, lumped[axis]["racking"] if lumped is not None else None
                ),
            }
        positions.append(entry)

    grid: dict[str, list[dict[str, Any]]] = {"x": [], "y": []}
    if is_corexy and workspace_frf is not None:
        for v in workspace_frf.v_coords:
            for u in workspace_frf.u_coords:
                lumped = corexy_gantry_modes(
                    assembly, float(u), float(v), inertia=inertia, yaw_compliance=yaw_c, joint_x=joint_x
                )
                if lumped is None:
                    continue
                for axis in ("x", "y"):
                    f_axis = _grid_freq(workspace_frf, axis, float(u), float(v))
                    rk = lumped[axis]["racking"]
                    grid[axis].append(
                        {
                            "u_rel": round(float(u), 3),
                            "v_rel": round(float(v), 3),
                            "axis_freq_hz": round(f_axis, 2) if f_axis else None,
                            "racking_freq_hz": round(rk["freq_ratio"] * f_axis, 1) if f_axis else None,
                            "racking_freq_ratio": round(rk["freq_ratio"], 3),
                            "racking_toolhead_share": round(rk["toolhead_share"], 4),
                        }
                    )

    notes: dict[str, str] = {}
    for axis in ("x", "y"):
        if not is_corexy:
            notes[axis] = (
                "No racking model: only CoreXY gantries are modelled (the FE locks the gantry to its "
                "rails in the drive direction, so it has no beam-yaw mode of its own)."
            )
            continue
        rks = {p["position"]: p[axis]["racking"] for p in positions if p.get(axis) and p[axis]["racking"]}
        if "centre" not in rks:
            notes[axis] = "No racking result: the belt routing graph has no A1/A2/B1/B2 branches."
            continue
        centre = rks["centre"]
        edges = [rk for name, rk in rks.items() if name != "centre"]
        grows = bool(edges) and all(e["toolhead_share"] > centre["toolhead_share"] for e in edges)
        ratios = [r["freq_ratio"] for r in rks.values()]
        msg = (
            f"Gantry racking (beam yaw) at {min(ratios):.2f}-{max(ratios):.2f}x the {axis.upper()} axis mode; "
            f"its toolhead share {'grows' if grows else 'does not grow'} toward the X edges "
            f"({100 * centre['toolhead_share']:.2f}% at centre, "
            + ", ".join(f"{100 * e['toolhead_share']:.2f}%" for e in edges)
            + " at the edges)."
        )
        if not any(r["within_50pct"] for r in rks.values()):
            msg += (
                " It is not within 50% of the axis mode at any of these positions: the belts, the motors and "
                "the carriages' yaw stiffness hold the beam yaw well above the belt mode in this model "
                "(rigid beam, with the FE's beam / XY-joint yaw flexibility in series)."
            )
        notes[axis] = msg

    s_a, s_b = _mismatch_scales_cached(assembly)
    return {
        "verification": "simulated, not hardware-verified",
        "positions": positions,
        "racking_grid": grid,
        "racking_notes": notes,
        "belt_ab_stiffness_scale": [round(float(s_a), 4), round(float(s_b), 4)],
    }


def compute_static_gantry_skew(
    assembly: AssemblyModel,
    *,
    square_size_mm: float = 100.0,
    tension_mismatch_pct: float | None = None,
) -> dict[str, Any] | None:
    """Predict static CoreXY gantry parallelogram skew from A/B belt tension mismatch.

    When Belt A and Belt B are tensioned to unequal static preloads ``T_A != T_B`` while motors
    equalize each loop, the opposing diagonal belt spans exert a net static racking couple
    ``tau = W_g * (T_B - T_A)`` across the XY-joint rail separation ``W_g = x_r - x_l``.
    This couple deflects the gantry against the series combination of Y-carriage rotational yaw
    stiffness (``_carriage_yaw_stiffness_nm_rad``) and FE-condensed beam/XY-joint yaw compliance
    (``structural_yaw_compliance_rad_per_nm``), producing a printed square diagonal discrepancy
    ``e_diag = sqrt(2) * L_sq * |sqrt(1 + sin(theta)) - sqrt(1 - sin(theta))| ~= sqrt(2) * L_sq * |theta|``.

    Returns ``None`` for non-CoreXY architectures.
    """
    spec = assembly.spec
    if spec.architecture != "corexy":
        return None
    from printsim.fea.components import operating_belt

    p_pct = (
        float(tension_mismatch_pct)
        if tension_mismatch_pct is not None
        else float(spec.effective_belt_tension_mismatch_pct)
    )
    belt_nom = operating_belt(spec, 1.0)
    t0 = float(belt_nom.pretension_n)
    t_a = max(0.0, t0 * (1.0 + p_pct / 200.0))
    t_b = max(0.0, t0 * (1.0 - p_pct / 200.0))
    delta_t = t_a - t_b  # positive when Belt A is tighter than Belt B

    x_l, x_r = xy_joint_x_m(assembly)
    w_g = max(abs(x_r - x_l), 1e-3)
    k_car_yaw = max(_carriage_yaw_stiffness_nm_rad(assembly), 1.0)
    c_struct = max(structural_yaw_compliance_rad_per_nm(assembly), 0.0)
    k_mech_yaw = 1.0 / (1.0 / k_car_yaw + c_struct)

    # Energized-motor belt + mechanical incremental yaw stiffness at bed centre
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    det = compute_drive_stiffness_details_n_per_m(assembly, "X", u_rel=0.5, v_rel=0.5)
    k_branch = dict(det.get("branch_k_by_id_n_m") or {})
    k_struct_bkt = max(float(det.get("k_bracket_n_m", 1e9)), 1.0)
    a = 0.5 * w_g
    k_belt_yaw = 0.0
    if set(k_branch) == {"A1", "A2", "B1", "B2"}:
        k_belt_yaw = sum(
            (1.0 / (1.0 / max(float(k), 1.0) + 4.0 / k_struct_bkt)) * (a * a)
            for k in k_branch.values()
        )
    k_total_yaw = k_mech_yaw + k_belt_yaw

    # Static racking torque (N*m) and settled skew angle (rad)
    torque_nm = -w_g * delta_t
    theta_rad = torque_nm / max(k_mech_yaw, 1e-6)
    sin_th = max(-0.999, min(0.999, math.sin(abs(theta_rad))))
    l_sq = max(float(square_size_mm), 1.0)
    diag_skew_mm = math.sqrt(2.0) * l_sq * abs(math.sqrt(1.0 + sin_th) - math.sqrt(1.0 - sin_th))

    # Acoustic pluck frequency delta on a 150 mm reference span
    mu = max(float(belt_nom.linear_mass_kg_m), 1e-6)
    span_ref_m = 0.150
    f_pluck_a_hz = math.sqrt(max(t_a, 0.0) / mu) / (2.0 * span_ref_m)
    f_pluck_b_hz = math.sqrt(max(t_b, 0.0) / mu) / (2.0 * span_ref_m)

    return {
        "tension_mismatch_pct": round(p_pct, 2),
        "pretension_mean_n": round(t0, 2),
        "tension_a_n": round(t_a, 2),
        "tension_b_n": round(t_b, 2),
        "tension_delta_n": round(delta_t, 2),
        "pluck_150mm_a_hz": round(f_pluck_a_hz, 1),
        "pluck_150mm_b_hz": round(f_pluck_b_hz, 1),
        "pluck_150mm_delta_hz": round(f_pluck_a_hz - f_pluck_b_hz, 1),
        "rail_span_mm": round(w_g * 1e3, 1),
        "racking_torque_nm": round(torque_nm, 4),
        "k_yaw_carriage_nm_rad": round(k_car_yaw, 1),
        "k_yaw_mechanical_nm_rad": round(k_mech_yaw, 1),
        "k_yaw_with_belts_nm_rad": round(k_total_yaw, 1),
        "skew_angle_rad": float(theta_rad),
        "skew_angle_mrad": round(theta_rad * 1e3, 4),
        "skew_angle_deg": round(math.degrees(theta_rad), 4),
        "square_size_mm": round(l_sq, 1),
        "diagonal_skew_mm": round(diag_skew_mm, 4),
    }

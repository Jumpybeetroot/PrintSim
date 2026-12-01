"""Idler and drive-shaft radial stiffness from measured gantry-kit geometry.

Each idler is modelled as what it physically is: a steel (or titanium) shaft, shoulder bolt or
standoff, held by its brackets, carrying a pulley or bearing stack, and loaded by the belt-wrap
resultant at the belt plane. The shaft is an Euler-Bernoulli beam (two-node Hermite elements);
the supports are one of

- ``embedded``: the shaft passes through a bore in the bracket over ``[z0, z1]``. The bore wall
  acts as an elastic foundation whose modulus follows Vesic (1961) for a beam bearing on an
  isotropic elastic solid, ``k_f = 0.65 (E_s d^4 / E_b I_b)^(1/12) E_s / (1 - nu_s^2)``
  (one-sided contact, since a bolt in a clearance hole bears on the loaded side only);
- ``clamp``: the shaft end face is screwed down onto a bracket face (standoffs, posts), which
  fixes its slope and lateral position there;
- ``bearing``: a deep-groove ball bearing seated in the bracket (live shafts, motor shafts),
  a radial spring with free rotation.

The belt load reaches the shaft either directly (``live`` pulley fixed to the shaft), through
a rigid toothed-idler hub that rides on its own internal bearings, or through a stack of plain
bearings whose outer rings carry the belt (load split by the belt's overlap with each ring).

Ball bearings follow the Palmgren point-contact law already used in PrintSim,
``delta = 0.00044 Q^(2/3) / D^(1/3)`` (mm, N), with the Stribeck/Harris radial load
distribution over ``Z`` balls including the internal radial clearance (Harris & Kotzalas,
Rolling Bearing Analysis, 5th ed., Vol. 1, Ch. 7). The bearing spring is linearised at the
reaction it actually carries (a few Newton-style passes).

Geometry is read from the kit STEP files in ``cad_sources/`` (gitignored, local); the numbers
below are the measured part extents along each shaft axis, in each file's own axis frame
(``z`` up). Where a value could not be read it is listed in the stack's ``assumptions``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

# Alloy steel shafts, ground dowels and 12.9 bolts (AISI 4140 class, MatWeb): same constant the
# legacy lumped model used. Titanium per ``titanium_grade5`` in the material catalog.
E_STEEL_PA = 205.0e9
E_TITANIUM_PA = 113.8e9

# Palmgren deep-groove contact law constant (mm, N) and the 5 mm bearing geometry the legacy
# model used for F695/695 (8 balls of 2.0 mm). Ball count and size are not in any of the kit
# CAD files (bearings are modelled as solid rings), so they stay as assumed.
PALMGREN_C_MM = 0.00044


@dataclass(frozen=True)
class BearingGeom:
    name: str
    n_balls: int
    ball_d_mm: float


BEARING_5MM = BearingGeom("5mm_bore_deep_groove", 8, 2.0)


def iso_thread_stress_diameter_mm(d_nom_mm: float, pitch_mm: float) -> float:
    """ISO 898-1 stress-area diameter ``(d2 + d3) / 2`` with ISO 724 basic dimensions."""
    d2 = d_nom_mm - 0.649519 * pitch_mm
    d3 = d_nom_mm - 1.226869 * pitch_mm
    return 0.5 * (d2 + d3)


# Coarse ISO pitches used by the kit fasteners.
_ISO_PITCH_MM = {3.0: 0.5, 4.0: 0.7, 5.0: 0.8, 6.0: 1.0}
M5_THREAD_D_MM = iso_thread_stress_diameter_mm(5.0, _ISO_PITCH_MM[5.0])  # 4.249 mm
M4_THREAD_D_MM = iso_thread_stress_diameter_mm(4.0, _ISO_PITCH_MM[4.0])  # 3.343 mm


@dataclass(frozen=True)
class Segment:
    """Shaft section between ``z0`` and ``z1`` (mm) of outer diameter ``d`` and bore ``d_in``."""

    z0: float
    z1: float
    d: float
    d_in: float = 0.0
    e_pa: float = E_STEEL_PA

    @property
    def ei_n_m2(self) -> float:
        return self.e_pa * math.pi * ((self.d * 1e-3) ** 4 - (self.d_in * 1e-3) ** 4) / 64.0


@dataclass(frozen=True)
class Support:
    kind: str  # "embedded" | "clamp" | "bearing"
    z0: float
    z1: float | None = None
    bearing: BearingGeom | None = None


@dataclass(frozen=True)
class Station:
    """Belt plane on this shaft: belt centre ``z_belt`` and how the load reaches the shaft.

    ``mode`` is ``"live"`` (pulley fixed to the shaft), ``"hub"`` (rigid toothed idler on
    internal bearings at ``ring_z``), or ``"rings"`` (plain bearing stack, outer rings carry the
    belt with weights ``ring_w``).
    """

    z_belt: float
    mode: str
    ring_z: tuple[float, ...] = ()
    ring_w: tuple[float, ...] = ()


@dataclass(frozen=True)
class ShaftStack:
    stack_id: str
    segments: tuple[Segment, ...]
    supports: tuple[Support, ...]
    stations: dict[str, Station] = field(hash=False, compare=False)
    source: str = ""
    assumptions: tuple[str, ...] = ()
    disc_spring_preload: bool = False


def palmgren_ball_constant_n_mm15(ball_d_mm: float) -> float:
    """Ball load-deflection constant ``K_n`` in ``Q = K_n delta^1.5`` (N, mm) from Palmgren."""
    return (ball_d_mm ** (1.0 / 3.0) / PALMGREN_C_MM) ** 1.5


def bearing_radial_stiffness_n_m(
    f_radial_n: float,
    bearing: BearingGeom = BEARING_5MM,
    radial_clearance_um: float = 0.0,
) -> tuple[float, float]:
    """Tangent radial stiffness (N/m) and ring shift (m) of a deep-groove bearing at load ``F_r``.

    Harris load distribution: ball ``j`` at ``psi_j = 2 pi j / Z`` deflects
    ``delta_j = delta_r cos(psi_j) - c_r`` (``c_r`` = half the diametral internal clearance),
    carries ``Q_j = K_n delta_j^1.5`` when positive, and ``F_r = sum Q_j cos(psi_j)``.
    """
    return _bearing_cached(
        float(f"{max(float(f_radial_n), 1e-3):.9g}"), bearing.n_balls, bearing.ball_d_mm,
        float(f"{max(float(radial_clearance_um), 0.0):.9g}"),
    )


@lru_cache(maxsize=65536)
def _bearing_cached(f: float, n_balls: int, ball_d_mm: float, clearance_um: float) -> tuple[float, float]:
    k_n = palmgren_ball_constant_n_mm15(ball_d_mm)
    c_r = clearance_um * 1e-3  # mm
    cos_p = [math.cos(2.0 * math.pi * j / n_balls) for j in range(n_balls)]
    cos_p = [c for c in cos_p if c > 1e-12]

    def load_and_slope(dr: float) -> tuple[float, float]:
        fl = sl = 0.0
        for c in cos_p:
            dj = dr * c - c_r
            if dj > 0.0:
                r = math.sqrt(dj)
                fl += k_n * dj * r * c
                sl += 1.5 * k_n * r * c * c
        return fl, sl

    # F(delta_r) is convex and increasing, so Newton started above the root converges from above.
    dr = c_r + (f / k_n) ** (2.0 / 3.0)
    for _ in range(60):
        fl, sl = load_and_slope(dr)
        step = (fl - f) / max(sl, 1e-30)
        dr -= step
        if abs(step) <= 1e-13 * max(dr, 1e-12):
            break
    _, sl = load_and_slope(dr)
    return sl * 1e3, dr * 1e-3


def vesic_foundation_modulus_pa(e_support_pa: float, nu_support: float, d_m: float, ei_n_m2: float) -> float:
    """Vesic (1961) foundation modulus (N/m per m of length) for a beam of width ``d``."""
    e_s = max(float(e_support_pa), 1.0e6)
    return 0.65 * (e_s * d_m**4 / max(ei_n_m2, 1e-12)) ** (1.0 / 12.0) * e_s / (1.0 - nu_support**2)


def _beam_element(ei: float, le: float) -> np.ndarray:
    c = ei / le**3
    return c * np.array(
        [
            [12.0, 6.0 * le, -12.0, 6.0 * le],
            [6.0 * le, 4.0 * le**2, -6.0 * le, 2.0 * le**2],
            [-12.0, -6.0 * le, 12.0, -6.0 * le],
            [6.0 * le, 2.0 * le**2, -6.0 * le, 4.0 * le**2],
        ]
    )


def _foundation_element(kf: float, le: float) -> np.ndarray:
    c = kf * le / 420.0
    return c * np.array(
        [
            [156.0, 22.0 * le, 54.0, -13.0 * le],
            [22.0 * le, 4.0 * le**2, 13.0 * le, -3.0 * le**2],
            [54.0, 13.0 * le, 156.0, -22.0 * le],
            [-13.0 * le, -3.0 * le**2, -22.0 * le, 4.0 * le**2],
        ]
    )


def _segment_at(stack: ShaftStack, z: float) -> Segment:
    for s in stack.segments:
        if s.z0 - 1e-9 <= z <= s.z1 + 1e-9:
            return s
    raise ValueError(f"{stack.stack_id}: no shaft section at z = {z:.2f} mm")


@lru_cache(maxsize=1024)
def _condensed_shaft(
    stack_id: str, station_key: str, e_support_pa: float, nu_support: float, max_element_mm: float
) -> tuple[np.ndarray, tuple[float, ...]]:
    """Shaft + foundation + clamps condensed onto the bearing / ring / load nodes (Schur)."""
    return _condense(SHAFT_STACKS[stack_id], station_key, e_support_pa, nu_support, max_element_mm)


def _interface_points(stack: ShaftStack, st: Station) -> tuple[float, ...]:
    pts = [sp.z0 for sp in stack.supports if sp.kind == "bearing"]
    pts += list(st.ring_z)
    if st.mode == "live":
        pts.append(st.z_belt)
    out: list[float] = []
    for v in pts:
        if all(abs(v - u) > 1e-9 for u in out):
            out.append(v)
    return tuple(out)


def _condense(
    stack: ShaftStack, station_key: str, e_support_pa: float, nu_support: float, max_element_mm: float
) -> tuple[np.ndarray, tuple[float, ...]]:
    st = stack.stations[station_key]
    pts: set[float] = set()
    for sg in stack.segments:
        pts.update((sg.z0, sg.z1))
    for sp in stack.supports:
        pts.add(sp.z0)
        if sp.z1 is not None:
            pts.add(sp.z1)
    iface = _interface_points(stack, st)
    pts.update(iface)
    zb = sorted(pts)
    nodes: list[float] = [zb[0]]
    for a_, b_ in zip(zb[:-1], zb[1:]):
        n = max(1, int(math.ceil((b_ - a_) / max_element_mm - 1e-9)))
        nodes.extend(a_ + (b_ - a_) * (i + 1) / n for i in range(n))
    z = np.array(nodes) * 1e-3
    nn = len(z)

    def node(zmm: float) -> int:
        return int(np.argmin(np.abs(z - zmm * 1e-3)))

    k = np.zeros((2 * nn, 2 * nn))
    for e in range(nn - 1):
        le = z[e + 1] - z[e]
        if le <= 0.0:
            continue
        zm = 0.5 * (nodes[e] + nodes[e + 1])
        seg = _segment_at(stack, zm)
        ke = _beam_element(seg.ei_n_m2, le)
        for sp in stack.supports:
            if sp.kind == "embedded" and sp.z1 is not None and sp.z0 - 1e-9 <= zm <= sp.z1 + 1e-9:
                kf = vesic_foundation_modulus_pa(e_support_pa, nu_support, seg.d * 1e-3, seg.ei_n_m2)
                ke = ke + _foundation_element(kf, le)
        k[2 * e : 2 * e + 4, 2 * e : 2 * e + 4] += ke
    diag = np.abs(np.diag(k))
    tscale = float(np.max(diag[0::2])) or 1.0
    rscale = float(np.max(diag[1::2])) or 1.0
    for sp in stack.supports:
        if sp.kind == "clamp":
            i = node(sp.z0)
            k[2 * i, 2 * i] += 1e6 * tscale
            k[2 * i + 1, 2 * i + 1] += 1e6 * rscale
    ic = [2 * node(v) for v in iface]
    io = [d for d in range(2 * nn) if d not in set(ic)]
    k_ii = k[np.ix_(ic, ic)]
    k_io = k[np.ix_(ic, io)]
    k_oo = k[np.ix_(io, io)]
    k_c = k_ii - k_io @ np.linalg.solve(k_oo, k_io.T)
    return 0.5 * (k_c + k_c.T), iface


def solve_stack_stiffness(
    stack: ShaftStack,
    station_key: str,
    f_belt_n: float,
    e_support_pa: float,
    nu_support: float = 0.33,
    radial_clearance_um: float = 0.0,
    bearing_stiffness_mult: float = 1.0,
    rigid_bearings: bool = False,
    max_element_mm: float = 0.5,
) -> dict[str, float]:
    """Radial stiffness (N/m) of ``stack`` at belt plane ``station_key`` under belt load ``F``.

    The shaft with its bores and clamps is condensed onto the bearing, ring and load nodes;
    the bearing springs are then linearised at the reactions they carry.
    """
    st = stack.stations[station_key]
    f = max(float(f_belt_n), 0.5)
    if SHAFT_STACKS.get(stack.stack_id) is stack:
        k_c, iface = _condensed_shaft(
            stack.stack_id, station_key, float(e_support_pa), float(nu_support), float(max_element_mm)
        )
    else:
        k_c, iface = _condense(stack, station_key, float(e_support_pa), float(nu_support), float(max_element_mm))
    ni = len(iface)

    def at(zmm: float) -> int:
        return min(range(ni), key=lambda j: abs(iface[j] - zmm))

    ground = [(at(sp.z0), sp.bearing or BEARING_5MM) for sp in stack.supports if sp.kind == "bearing"]
    ring_i = [at(zr) for zr in st.ring_z]
    n_extra = len(st.ring_z) if st.mode == "rings" else (2 if st.mode == "hub" else 0)
    ndof = ni + n_extra
    load = np.zeros(ndof)
    meas = np.zeros(ndof)
    if st.mode == "live":
        load[at(st.z_belt)] = f
        meas[at(st.z_belt)] = 1.0
        ring_f: list[float] = []
    elif st.mode == "rings":
        w = np.asarray(st.ring_w, dtype=float)
        w = w / max(float(w.sum()), 1e-12)
        load[ni:] = f * w
        meas[ni:] = w
        ring_f = list(f * w)
    else:
        load[ni] = f
        meas[ni] = 1.0
        ring_f = [f / max(len(st.ring_z), 1)] * len(st.ring_z)
    ground_f = [f / max(len(ground), 1)] * len(ground)
    k_rigid = 1e4 * (float(np.max(np.abs(np.diag(k_c)))) or 1.0)

    def kb(fl: float, geom: BearingGeom) -> float:
        if rigid_bearings:
            return k_rigid
        return bearing_stiffness_mult * bearing_radial_stiffness_n_m(fl, geom, radial_clearance_um)[0]

    x = np.zeros(ndof)
    for _ in range(8):
        kk = np.zeros((ndof, ndof))
        kk[:ni, :ni] = k_c
        kg = []
        for i, geom in ground:
            kv = kb(ground_f[len(kg)], geom)
            kk[i, i] += kv
            kg.append(kv)
        kr = []
        tvecs = []
        for j, i in enumerate(ring_i):
            kv = kb(ring_f[j], BEARING_5MM)
            kr.append(kv)
            t = np.zeros(ndof)
            t[i] = -1.0
            if st.mode == "rings":
                t[ni + j] = 1.0
            else:
                t[ni] = 1.0
                t[ni + 1] = (st.ring_z[j] - st.z_belt) * 1e-3
            tvecs.append(t)
            kk += kv * np.outer(t, t)
        x = np.linalg.solve(kk, load)
        if rigid_bearings:
            break
        new_g = [max(abs(kv * x[i]), 1e-3) for (i, _), kv in zip(ground, kg)]
        new_r = [max(abs(kv * float(t @ x)), 1e-3) for kv, t in zip(kr, tvecs)]
        done = all(abs(a_ - b_) <= 1e-6 * max(b_, 1e-9) for a_, b_ in zip(new_g + new_r, ground_f + ring_f))
        ground_f, ring_f = new_g, new_r
        if done:
            break
    delta = float(meas @ x)
    return {"k_n_m": f / max(delta, 1e-15), "deflection_m": delta, "f_belt_n": f}


def stack_stiffness_breakdown(
    stack: ShaftStack,
    station_key: str,
    f_belt_n: float,
    e_support_pa: float,
    nu_support: float = 0.33,
    radial_clearance_um: float = 0.0,
    bearing_stiffness_mult: float = 1.0,
) -> dict[str, float]:
    """Total stiffness plus the shaft-and-support part (bearings rigid) and the bearing part."""
    tot = solve_stack_stiffness(
        stack, station_key, f_belt_n, e_support_pa, nu_support, radial_clearance_um, bearing_stiffness_mult
    )
    rig = solve_stack_stiffness(
        stack, station_key, f_belt_n, e_support_pa, nu_support, radial_clearance_um, bearing_stiffness_mult,
        rigid_bearings=True,
    )
    k_tot, k_shaft = tot["k_n_m"], rig["k_n_m"]
    c_brg = max(1.0 / k_tot - 1.0 / k_shaft, 1e-15)
    return {
        "k_idler_n_m": k_tot,
        "k_shaft_n_m": k_shaft,
        "k_bearing_n_m": 1.0 / c_brg,
        "deflection_m": tot["deflection_m"],
    }


# ---------------------------------------------------------------------------------------------
# Measured kit stacks
# ---------------------------------------------------------------------------------------------

_SMOOTH_PAIR_W = (0.5, 0.5)  # 6 mm belt centred on two 4 mm F695 rings: 3 mm overlap each
_TRIPLE_9MM_W_4_4_4 = (2.5, 4.0, 2.5)  # 9 mm belt on F695(4) + 695(4) + F695(4)
_TRIPLE_9MM_W_4_5_4 = (2.0, 5.0, 2.0)  # 9 mm belt on F695(4) + 695(5) + F695(4)

_V24 = "cad_sources/voron_24/extracted/Voron_2.4r2_Assembly.step"
_MONO = "cad_sources/monolith_onshape/{xy_left,rear_left,front_left}.step"
_GKD = "cad_sources/siboor/gkd_cnc/Voron-Trident-CNC-Gantry v1.stp"
_VZ = "cad_sources/vzbot/Vz-330_v1.2.zip (Vz-330_WEB v2.step)"

_NEMA17_ASSUMPTIONS = (
    "NEMA 17 front bearing centre 0.5 mm inside the body face (5 mm bearing flush with a 2 mm pilot boss);"
    " rear bearing 37 mm behind it; rotor between them treated as rigid (22 mm section)",
    "motor bearings use the 5 mm bearing law (8 balls of 2.0 mm)",
)
_BALL_ASSUMPTION = "bearing ball count and size not in CAD: 8 balls of 2.0 mm (legacy value)"
_HUB_ASSUMPTION = "toothed idler internal bearings not modelled in CAD: two, centred 2.5 mm in from each idler face"


def _bolt_m5_shcs(tip: float, length: float, e_pa: float = E_STEEL_PA) -> tuple[Segment, ...]:
    """ISO 4762 M5 socket head cap screw: thread length b = 22 mm for L > 25, head dk 8.5 x k 5."""
    under_head = tip + length
    thr_end = tip + (22.0 if length > 25.0 else length)
    segs = [Segment(tip, thr_end, M5_THREAD_D_MM, e_pa=e_pa)]
    if under_head > thr_end:
        segs.append(Segment(thr_end, under_head, 5.0, e_pa=e_pa))
    segs.append(Segment(under_head, under_head + 5.0, 8.5, e_pa=e_pa))
    return tuple(segs)


def _bolt_m5_bhcs(tip: float, length: float) -> tuple[Segment, ...]:
    """ISO 7380 M5 button head: threaded to the head, head dk 9.5 x k 2.75."""
    under_head = tip + length
    return (Segment(tip, under_head, M5_THREAD_D_MM), Segment(under_head, under_head + 2.75, 9.5))


def _nema17(face_z: float, motor_up: bool, outboard_z: float | None, shaft_end: float) -> tuple[tuple[Segment, ...], tuple[Support, ...]]:
    """NEMA 17 output shaft (5 mm) from the front bearing to ``shaft_end`` plus the rotor span."""
    sgn = 1.0 if motor_up else -1.0
    b_front = face_z + sgn * 0.5
    b_rear = b_front + sgn * 37.0
    lo_rot, hi_rot = sorted((b_front, b_rear))
    lo_sh, hi_sh = sorted((shaft_end, b_front))
    segs = (Segment(lo_sh, hi_sh, 5.0), Segment(lo_rot, hi_rot, 22.0))
    sup = [Support("bearing", b_front, bearing=BEARING_5MM), Support("bearing", b_rear, bearing=BEARING_5MM)]
    if outboard_z is not None:
        sup.append(Support("bearing", outboard_z, bearing=BEARING_5MM))
    return tuple(sorted(segs, key=lambda g: g.z0)), tuple(sup)


def _stack_nema(stack_id, face_z, motor_up, outboard_z, shaft_end, z_belt, source, extra=()):
    segs, sups = _nema17(face_z, motor_up, outboard_z, shaft_end)
    return ShaftStack(
        stack_id, segs, sups, {"belt": Station(z_belt, "live")}, source, _NEMA17_ASSUMPTIONS + tuple(extra)
    )


def _build_stacks() -> dict[str, ShaftStack]:
    s: dict[str, ShaftStack] = {}

    # --- Voron 2.4r2 stock printed (ABS) parts: VoronDesign 2.4r2 assembly STEP -----------------
    # XY Joint - Left, M5x40 SHCS (3): toothed GT2 20T Gates idler 67.91-77.91 (lower plane),
    # printed joint bores 43.91-67.71 (bolt from 48.91, captive nut 48.5-52.9) and 78.11-93.91.
    s["v24_xy_toothed"] = ShaftStack(
        "v24_xy_toothed",
        _bolt_m5_shcs(48.91, 40.0),
        (Support("embedded", 48.91, 67.71), Support("embedded", 78.11, 93.91)),
        {"belt": Station(72.91, "hub", (70.41, 75.41))},
        f"{_V24}: XY Joint - Left / M5x40 SHCS (3), GT2 20T Idler Gates (1)",
        (_HUB_ASSUMPTION, _BALL_ASSUMPTION),
    )
    # XY Joint - Left, M5x40 SHCS (4): F695 pair 78.91-86.91 (upper plane), 1 mm shims,
    # printed bores 48.91-77.91 and 87.91-93.91 (head in counterbore).
    s["v24_xy_smooth"] = ShaftStack(
        "v24_xy_smooth",
        _bolt_m5_shcs(48.91, 40.0),
        (Support("embedded", 48.91, 77.91), Support("embedded", 87.91, 93.91)),
        {"belt": Station(82.91, "rings", (80.91, 84.91), _SMOOTH_PAIR_W)},
        f"{_V24}: XY Joint - Left / M5x40 SHCS (4), F695 ZZ (11), (12)",
        (_BALL_ASSUMPTION,),
    )
    # Front Idler B, M5x40 SHCS (1): F695 pair 69-77 (lower plane), tensioner + frame bores
    # 55.5-68 and 78-100.4 (nut at the tip 55.4-60.1).
    s["v24_front_lower"] = ShaftStack(
        "v24_front_lower",
        _bolt_m5_shcs(55.4, 40.0),
        (Support("embedded", 55.5, 68.0), Support("embedded", 78.0, 100.4)),
        {"belt": Station(73.0, "rings", (71.0, 75.0), _SMOOTH_PAIR_W)},
        f"{_V24}: Front Idler B / Tensioner B / M5x40 SHCS (1), F695 ZZ, (18)",
        (_BALL_ASSUMPTION,),
    )
    # Front Idler A (upper plane, F695 15/16 at 79-87): supports taken from the part bounding
    # boxes (bottom part to 84.6 minus the bearing pocket, top part from 81), not sectioned.
    s["v24_front_upper"] = ShaftStack(
        "v24_front_upper",
        _bolt_m5_shcs(55.5, 40.0),
        (Support("embedded", 55.5, 78.0), Support("embedded", 88.0, 100.5)),
        {"belt": Station(83.0, "rings", (81.0, 85.0), _SMOOTH_PAIR_W)},
        f"{_V24}: Front Idler A / Tensioner A / M5x40 SHCS (10), F695 ZZ (15), (16)",
        (_BALL_ASSUMPTION, "upper front idler bore lengths from part bounding boxes, not sectioned"),
    )
    # B Drive, M5x30 BHCS (2): double stack, F695 pairs 69-77 (lower) and 79-87 (upper),
    # frame lower bore 63-68 (thread engaged in the print), frame upper bore 88-93 + head.
    s["v24_ab_double"] = ShaftStack(
        "v24_ab_double",
        _bolt_m5_bhcs(63.0, 30.0),
        (Support("embedded", 63.0, 68.0), Support("embedded", 88.0, 95.75)),
        {
            "lower": Station(73.0, "rings", (71.0, 75.0), _SMOOTH_PAIR_W),
            "upper": Station(83.0, "rings", (81.0, 85.0), _SMOOTH_PAIR_W),
        },
        f"{_V24}: B Drive / M5x30 BHCS (2), Idler Assembly (3), (5)",
        (_BALL_ASSUMPTION,),
    )
    # B Drive, M5x30 BHCS (3): single stack 69-77 (lower), frame bores 63-68 and 78-93 + head.
    s["v24_ab_single_lower"] = ShaftStack(
        "v24_ab_single_lower",
        _bolt_m5_bhcs(63.0, 30.0),
        (Support("embedded", 63.0, 68.0), Support("embedded", 78.0, 95.75)),
        {"belt": Station(73.0, "rings", (71.0, 75.0), _SMOOTH_PAIR_W)},
        f"{_V24}: B Drive / M5x30 BHCS (3), Idler Assembly (4)",
        (_BALL_ASSUMPTION,),
    )
    # A Drive, M5x30 BHCS (6): single stack 79-87 (upper); A frame mirrors B, bore 63-78 below.
    s["v24_ab_single_upper"] = ShaftStack(
        "v24_ab_single_upper",
        _bolt_m5_bhcs(63.0, 30.0),
        (Support("embedded", 63.0, 78.0), Support("embedded", 88.0, 95.75)),
        {"belt": Station(83.0, "rings", (81.0, 85.0), _SMOOTH_PAIR_W)},
        f"{_V24}: A Drive / M5x30 BHCS (6), Idler Assembly (7)",
        (_BALL_ASSUMPTION, "A-drive single idler bore lengths mirrored from the B drive"),
    )
    # NEMA17 on the A/B drive: body face at 63, 24 mm shaft to 86.9, no outboard bearing
    # (Drive Frame Upper starts at 88). GT2 20T 6 mm pulleys: B teeth centred on the lower
    # plane (73), A on the upper plane (83).
    s["v24_motor_lower"] = _stack_nema("v24_motor_lower", 63.0, False, None, 86.9, 73.0,
                                       f"{_V24}: B Drive / NEMA17 Black (1), GT2 20T 6mm")
    s["v24_motor_upper"] = _stack_nema("v24_motor_upper", 63.0, False, None, 86.9, 83.0,
                                       f"{_V24}: A Drive / NEMA17 Black, GT2 20T 6mm (1)")

    # --- Monolith x LDO CNC 6061 (Onshape STEPs) ---------------------------------------------
    # XY left: live 5 mm LDO shaft -17.75..18.25 on F695 at -16.25 / +16.25, toothed core
    # flanges 1.25-12.25 -> upper plane 6.75; disc springs preload the inner races.
    s["mono_xy_live"] = ShaftStack(
        "mono_xy_live",
        (Segment(-17.75, 18.25, 5.0),),
        (Support("bearing", -16.25, bearing=BEARING_5MM), Support("bearing", 16.25, bearing=BEARING_5MM)),
        {"belt": Station(6.75, "live")},
        "cad_sources/monolith_onshape/xy_left.step: LDO 5 mm shaft, F695 x2, GT2 20T toothed core",
        (_BALL_ASSUMPTION, "spacer sleeve and pulley hub not counted in shaft bending"),
        disc_spring_preload=True,
    )
    # XY left smooth idler: F695 + 695 W5 + F695 (-13.5..-0.5, lower plane -7.0) on a 5 mm OD
    # M3 standoff -14.5..15.5 screwed into VC9-JLB (-18.5..-13.5) and VC9-JLA (13.5..18.5).
    _standoff = (Segment(-14.5, 15.5, 5.0, 2.5),)
    s["mono_xy_smooth"] = ShaftStack(
        "mono_xy_smooth",
        _standoff,
        (
            Support("clamp", -14.5), Support("embedded", -14.5, -13.5),
            Support("clamp", 15.5), Support("embedded", 13.5, 15.5),
        ),
        {"belt": Station(-7.0, "rings", (-11.5, -7.0, -2.5), _TRIPLE_9MM_W_4_5_4)},
        "cad_sources/monolith_onshape/xy_left.step: Custom M3x30 standoff, F695/695 W5/F695",
        (_BALL_ASSUMPTION, "standoff bore 2.5 mm (M3 tap drill); screwed ends treated as fixed"),
    )
    # Rear left live toothed idler: shaft -18..18, F695 at -16 / +16, flanges -12..-1 -> -6.5.
    s["mono_rear_live"] = ShaftStack(
        "mono_rear_live",
        (Segment(-18.0, 18.0, 5.0),),
        (Support("bearing", -16.0, bearing=BEARING_5MM), Support("bearing", 16.0, bearing=BEARING_5MM)),
        {"belt": Station(-6.5, "live")},
        "cad_sources/monolith_onshape/rear_left.step: LDO 5 mm shaft, F695 x2, GT2 20T toothed core",
        (_BALL_ASSUMPTION, "spacer sleeve and pulley hub not counted in shaft bending"),
        disc_spring_preload=True,
    )
    # Rear left smooth idler: bearing stack 0..13 (upper, 6.5) on an M3x24 standoff -9.2..14.8.
    s["mono_rear_smooth"] = ShaftStack(
        "mono_rear_smooth",
        (Segment(-9.2, 14.8, 5.0, 2.5),),
        (
            Support("clamp", -9.2), Support("embedded", -9.2, -0.5),
            Support("clamp", 14.8), Support("embedded", 13.5, 14.8),
        ),
        {"belt": Station(6.5, "rings", (2.0, 6.5, 11.0), _TRIPLE_9MM_W_4_5_4)},
        "cad_sources/monolith_onshape/rear_left.step: Custom M3x24 standoff, F695/695 W5/F695",
        (_BALL_ASSUMPTION, "standoff bore 2.5 mm (M3 tap drill); screwed ends treated as fixed"),
    )
    # Front left smooth idler: stack -13..0 (lower, -6.5), plates VT9-FLB to -13, VT9-FLA from 8.5;
    # standoff length as on the XY joint (M3x30).
    s["mono_front_smooth"] = ShaftStack(
        "mono_front_smooth",
        _standoff,
        (
            Support("clamp", -14.5), Support("embedded", -14.5, -13.0),
            Support("clamp", 15.5), Support("embedded", 8.5, 15.5),
        ),
        {"belt": Station(-6.5, "rings", (-11.0, -6.5, -2.0), _TRIPLE_9MM_W_4_5_4)},
        "cad_sources/monolith_onshape/front_left.step: Custom M3x30 standoff, F695/695 W5/F695",
        (_BALL_ASSUMPTION, "standoff extent taken from the XY joint standoff of the same part number"),
    )
    # Monolith motors point down: stator face at 16.5, S45R shaft to -26.5, outboard F695 at
    # -16.6. Rear left belt (flange 12-13.5, hub -6.5..1) at 6.5 (upper); front left at -6.5.
    s["mono_motor_upper"] = _stack_nema("mono_motor_upper", 16.5, True, -16.6, -26.5, 6.5,
                                        "cad_sources/monolith_onshape/rear_left.step: Stepper shaft S45R, F695")
    s["mono_motor_lower"] = _stack_nema("mono_motor_lower", 16.5, True, -16.6, -26.5, -6.5,
                                        "cad_sources/monolith_onshape/front_left.step: Stepper shaft S45R, F695")

    # --- Siboor / GKD CNC 6061 gantry ------------------------------------------------------
    # Custom posts -16..16 seated 3 mm deep in 7 mm plates (inner faces at -13 / +13), M3 screw
    # and washer at each end. Bearing stacks F695(4) + 695(4) + F695(4) at -13..-1 / 1..13.
    _post_sup = (
        Support("clamp", -16.0), Support("embedded", -16.0, -13.0),
        Support("clamp", 16.0), Support("embedded", 13.0, 16.0),
    )
    _post = (Segment(-16.0, 16.0, 5.0),)
    _gkd_assume = (_BALL_ASSUMPTION, "post diameter 5 mm over the span (bearing bore); screwed ends treated as fixed")
    s["gkd_post_smooth"] = ShaftStack(
        "gkd_post_smooth",
        _post,
        _post_sup,
        {
            "lower": Station(-7.0, "rings", (-11.0, -7.0, -3.0), _TRIPLE_9MM_W_4_4_4),
            "upper": Station(7.0, "rings", (3.0, 7.0, 11.0), _TRIPLE_9MM_W_4_4_4),
        },
        f"{_GKD}: 轴承柱 (bearing post), 轴承-F695ZZ / 695ZZ",
        _gkd_assume,
    )
    # Toothed idler post: 惰轮2GT-9-20T 13 mm at -13.5..-0.5, plates from +/-13.5.
    s["gkd_post_toothed"] = ShaftStack(
        "gkd_post_toothed",
        _post,
        (
            Support("clamp", -16.0), Support("embedded", -16.0, -13.5),
            Support("clamp", 16.0), Support("embedded", 13.5, 16.0),
        ),
        {
            "lower": Station(-7.0, "hub", (-11.0, -3.0)),
            "upper": Station(7.0, "hub", (3.0, 11.0)),
        },
        f"{_GKD}: 惰轮柱 (idler post), 惰轮2GT-9-20T",
        _gkd_assume + (_HUB_ASSUMPTION,),
    )
    # 4248 motor with 45 mm shaft, motor below: face at -20, outboard F695 in AB电机盖 at 22.
    # 同步轮2GT-9-20T: B motor belt at -7 (lower), A motor at +7 (upper).
    s["gkd_motor_lower"] = _stack_nema("gkd_motor_lower", -20.0, False, 22.0, 25.0, -7.0,
                                       f"{_GKD}: B电机座 / 4248电机-45出轴, AB电机盖 F695ZZ")
    s["gkd_motor_upper"] = _stack_nema("gkd_motor_upper", -20.0, False, 22.0, 25.0, 7.0,
                                       f"{_GKD}: A电机座 / 4248电机-45出轴, AB电机盖 F695ZZ")

    # --- VzBot Vz330 ------------------------------------------------------------------------
    # Front idlers: ISO 7379 shoulder bolt, 5 mm shoulder 36.2-56.2, M4 thread 28.2-36.2 into a
    # captive nut, head 56.2-60.5. Toothed 20T idler 36-44.5 (lower) on two 5x8 bearings at
    # 37.5 / 43.0 (AWD idler components); bores 30-36 and 44.54-60.
    _vz_sb = (Segment(28.2, 36.2, M4_THREAD_D_MM), Segment(36.2, 56.2, 5.0), Segment(56.2, 60.5, 8.0))
    s["vz_front_lower"] = ShaftStack(
        "vz_front_lower",
        _vz_sb,
        (Support("embedded", 30.0, 36.0), Support("embedded", 44.54, 60.0)),
        {"belt": Station(40.25, "hub", (37.5, 43.0))},
        f"{_VZ}: 2WD Front Idlers mounts Left / 20mm shoulder bolt v1, GT2 20-Tooth Idler Pulley",
        (_BALL_ASSUMPTION, "shoulder bolt alloy steel (CAD gives no material)"),
    )
    s["vz_front_upper"] = ShaftStack(
        "vz_front_upper",
        _vz_sb,
        (Support("embedded", 30.0, 45.4), Support("embedded", 54.0, 60.0)),
        {"belt": Station(49.75, "hub", (47.0, 52.5))},
        f"{_VZ}: 2WD Front Idlers mounts Left / 20mm shoulder bolt v1:2",
        (_BALL_ASSUMPTION, "shoulder bolt alloy steel (CAD gives no material)"),
    )
    # XY joints (Y gantry printed - TS / ST): M5x30 titanium SHCS, lock nut 28-33.1.
    s["vz_xy_lower"] = ShaftStack(
        "vz_xy_lower",
        _bolt_m5_shcs(28.83, 30.0, E_TITANIUM_PA),
        (Support("embedded", 31.0, 36.0), Support("embedded", 44.6, 63.83)),
        {"belt": Station(40.25, "hub", (37.5, 43.0))},
        f"{_VZ}: Y gantry printed - TS v50 / M5_ 30mm Titanium Socket Head Screw",
        (_BALL_ASSUMPTION, "XY idler bearings as on the AWD front idlers"),
    )
    s["vz_xy_upper"] = ShaftStack(
        "vz_xy_upper",
        _bolt_m5_shcs(28.83, 30.0, E_TITANIUM_PA),
        (Support("embedded", 31.0, 45.4), Support("embedded", 54.0, 63.83)),
        {"belt": Station(49.75, "hub", (47.0, 52.5))},
        f"{_VZ}: Y gantry printed - ST v7 / M5_ 30mm Titanium Socket Head Screw (1)",
        (_BALL_ASSUMPTION, "XY idler bearings as on the AWD front idlers"),
    )
    return s


SHAFT_STACKS: dict[str, ShaftStack] = _build_stacks()

# (role group, belt plane) -> (stack id, station key). Planes: "A" = upper, "B" = lower.
# Role groups: "xy" (XY-joint idlers), "front" (front corner idlers), "rear_corner" (idler of the
# other loop on a rear drive), "rear_guide" (own-loop guide next to the motor), "drive" (motor).
_V24_MAP = {
    ("xy", "A"): ("v24_xy_smooth", "belt"),
    ("xy", "B"): ("v24_xy_toothed", "belt"),
    ("front", "A"): ("v24_front_upper", "belt"),
    ("front", "B"): ("v24_front_lower", "belt"),
    ("rear_corner", "A"): ("v24_ab_double", "upper"),
    ("rear_corner", "B"): ("v24_ab_double", "lower"),
    ("rear_guide", "A"): ("v24_ab_single_upper", "belt"),
    ("rear_guide", "B"): ("v24_ab_single_lower", "belt"),
    ("drive", "A"): ("v24_motor_upper", "belt"),
    ("drive", "B"): ("v24_motor_lower", "belt"),
}
_MONO_MAP = {
    ("xy", "A"): ("mono_xy_live", "belt"),
    ("xy", "B"): ("mono_xy_smooth", "belt"),
    ("front", "A"): ("mono_xy_smooth", "belt"),
    ("front", "B"): ("mono_front_smooth", "belt"),
    ("rear_corner", "A"): ("mono_rear_smooth", "belt"),
    ("rear_corner", "B"): ("mono_rear_live", "belt"),
    ("rear_guide", "A"): ("mono_rear_smooth", "belt"),
    ("rear_guide", "B"): ("mono_rear_live", "belt"),
    ("drive", "A"): ("mono_motor_upper", "belt"),
    ("drive", "B"): ("mono_motor_lower", "belt"),
}
_GKD_MAP = {
    ("xy", "A"): ("gkd_post_smooth", "upper"),
    ("xy", "B"): ("gkd_post_toothed", "lower"),
    ("front", "A"): ("gkd_post_smooth", "upper"),
    ("front", "B"): ("gkd_post_smooth", "lower"),
    ("rear_corner", "A"): ("gkd_post_smooth", "upper"),
    ("rear_corner", "B"): ("gkd_post_smooth", "lower"),
    ("rear_guide", "A"): ("gkd_post_smooth", "upper"),
    ("rear_guide", "B"): ("gkd_post_smooth", "lower"),
    ("drive", "A"): ("gkd_motor_upper", "belt"),
    ("drive", "B"): ("gkd_motor_lower", "belt"),
}
_VZ_MAP = {
    ("xy", "A"): ("vz_xy_upper", "belt"),
    ("xy", "B"): ("vz_xy_lower", "belt"),
    ("front", "A"): ("vz_front_upper", "belt"),
    ("front", "B"): ("vz_front_lower", "belt"),
}

KIT_STACK_MAP: dict[str, dict[tuple[str, str], tuple[str, str]]] = {
    "voron_stock_printed": _V24_MAP,
    "ldo_voron_kit": _V24_MAP,  # LDO kit ships the VoronDesign printed parts and hardware
    "monolith_ldo_cnc_awd": _MONO_MAP,
    "monolith_ldo_cnc_2wd": _MONO_MAP,
    "siboor_cnc_awd": _GKD_MAP,
    "siboor_cnc_2wd": _GKD_MAP,
    "vzbot_330_awd": _VZ_MAP,
    "vzbot_330_2wd": _VZ_MAP,
}

# Kit roles whose geometry could not be read: they keep the legacy lumped model (assumed).
UNMEASURED_KIT_ROLES: dict[str, tuple[str, ...]] = {
    "vzbot_330_awd": ("rear_corner", "rear_guide", "drive"),
    "vzbot_330_2wd": ("rear_corner", "rear_guide", "drive"),
    "procedural": ("xy", "front", "rear_corner", "rear_guide", "drive"),
    "auto": ("xy", "front", "rear_corner", "rear_guide", "drive"),
}


def role_group(role: str, station: str) -> str:
    """Map a belt-graph pulley role/station to a measured role group."""
    if role == "drive":
        return "drive"
    if role == "xy_joint_idler":
        return "xy"
    if role == "guide_idler":
        return "rear_guide"
    if station in ("fl", "fr"):
        return "front"
    return "rear_corner"


def lookup_stack(kit_id: str, role: str, station: str, plane: str) -> tuple[ShaftStack, str] | None:
    m = KIT_STACK_MAP.get(kit_id)
    if not m:
        return None
    ref = m.get((role_group(role, station), plane))
    if ref is None:
        return None
    return SHAFT_STACKS[ref[0]], ref[1]


@lru_cache(maxsize=4096)
def _cached_breakdown(stack_id, station_key, f_q, e_q, nu_q, c_q, mult_q):
    return stack_stiffness_breakdown(SHAFT_STACKS[stack_id], station_key, f_q, e_q, nu_q, c_q, mult_q)


def cached_stack_breakdown(
    stack: ShaftStack,
    station_key: str,
    f_belt_n: float,
    e_support_pa: float,
    nu_support: float,
    radial_clearance_um: float,
    bearing_stiffness_mult: float,
) -> dict[str, float]:
    """Memoised :func:`stack_stiffness_breakdown` for catalog stacks (inputs rounded to 6 s.f.)."""

    def q(v: float) -> float:
        return float(f"{float(v):.6g}")

    return dict(
        _cached_breakdown(
            stack.stack_id, station_key, q(f_belt_n), q(e_support_pa), q(nu_support),
            q(radial_clearance_um), q(bearing_stiffness_mult),
        )
    )

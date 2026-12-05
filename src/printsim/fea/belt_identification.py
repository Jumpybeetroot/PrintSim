"""Identify a belt's in-place stiffness from measurements a printer owner can make.

The belt drive of one axis is a chain of springs under the moving mass ``m``:

    1 / (m (2 pi f)^2) = C_0 + G / EA

``f``   measured axis resonance (the main input-shaper peak) [Hz]
``G``   belt-path geometry factor [m]: ``1 / sum(1 / L_i)`` over the parallel belt branches
        between carriage and motor pulleys, fixed by frame size and toolhead position
``EA``  small-amplitude tensile stiffness of the belt as installed [N per unit strain]
``C_0`` everything else in series: tooth mesh, motor, mounts, frame, toolhead [m/N]

``G`` is the only term that changes with toolhead position, and ``EA`` the only one that changes
when the belt is swapped or re-tensioned. Three experiments therefore separate the belt from
the rest of the machine without assuming a datasheet-to-dynamic conversion factor:

* **Position sweep** - the same axis measured at several toolhead positions (`G` varies).
* **Belt swap** - the same machine with two belts of known stiffness ratio (`EA` varies).
* **Tension sweep** - the same belt at two pluck frequencies (`EA(T)` varies).

Tension itself comes from the plucked-span frequency, which is exact string physics.
"""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from printsim.geometry.builder import AssemblyModel

__all__ = [
    "BeltIdentification",
    "MassDeltaModalResult",
    "TwoLengthBeltRigResult",
    "WelchPeakResult",
    "axis_compliance_m_per_n",
    "belt_share_from_swap",
    "belt_stiffness_ratio_from_tension_sweep",
    "compute_high_res_welch_peak",
    "cord_geometry_factor_m",
    "identify_belt_from_position_sweep",
    "identify_belt_from_swap",
    "identify_belt_from_two_length_rig",
    "identify_belt_rig_from_csv",
    "identify_modal_stiffness_from_mass_delta",
    "pluck_frequency_hz",
    "tension_from_pluck_n",
]


def pluck_frequency_hz(
    tension_n: float, span_m: float, linear_mass_kg_m: float, flexural_rigidity_nm2: float = 0.0
) -> float:
    """Fundamental transverse frequency of a taut belt span with bending stiffness.

    ``f = (1 / 2L) sqrt(T / mu) sqrt(1 + pi^2 EI / (T L^2))`` (pinned ends). The bending term
    makes a short, slack span read high, as the Gates sonic-meter manual warns.
    """
    t = max(float(tension_n), 1e-9)
    length = max(float(span_m), 1e-6)
    mu = max(float(linear_mass_kg_m), 1e-9)
    ei = max(float(flexural_rigidity_nm2), 0.0)
    return (1.0 / (2.0 * length)) * math.sqrt(t / mu) * math.sqrt(1.0 + (math.pi**2) * ei / (t * length * length))


def tension_from_pluck_n(
    freq_hz: float, span_m: float, linear_mass_kg_m: float, flexural_rigidity_nm2: float = 0.0
) -> float:
    """Belt tension from a plucked-span frequency: ``T = 4 mu L^2 f^2 - pi^2 EI / L^2``.

    Exact inverse of `pluck_frequency_hz`; with ``EI = 0`` it is the Gates sonic-meter formula.
    """
    length = max(float(span_m), 1e-6)
    t = 4.0 * float(linear_mass_kg_m) * length * length * float(freq_hz) ** 2
    t -= (math.pi**2) * max(float(flexural_rigidity_nm2), 0.0) / (length * length)
    return max(t, 0.0)


def axis_compliance_m_per_n(freq_hz: float, moving_mass_kg: float) -> float:
    """Total series compliance seen by the moving mass at its resonance: ``1 / (m (2 pi f)^2)``."""
    return 1.0 / (max(float(moving_mass_kg), 1e-9) * (2.0 * math.pi * max(float(freq_hz), 1e-9)) ** 2)


def cord_geometry_factor_m(
    assembly: AssemblyModel, axis: str, u_rel: float | None = None, v_rel: float | None = None
) -> float:
    """Belt-path geometry factor ``G`` [m] at a toolhead position; cord compliance is ``G / EA``."""
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    details = compute_drive_stiffness_details_n_per_m(assembly, axis, u_rel=u_rel, v_rel=v_rel)
    return float(details["cord_geometry_factor_m"])


@dataclass
class BeltIdentification:
    """Result of separating belt cord stiffness from the rest of the drive chain."""

    method: str
    axis: str
    ea_in_place_n: float
    other_compliance_um_per_n: float
    belt_share_pct: float
    ea_over_datasheet_static: float | None = None
    r_squared: float | None = None
    ea_stderr_n: float | None = None
    n_points: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "axis": self.axis,
            "ea_in_place_n": round(self.ea_in_place_n, 1),
            "other_compliance_um_per_n": round(self.other_compliance_um_per_n, 4),
            "belt_share_pct": round(self.belt_share_pct, 1),
            "ea_over_datasheet_static": (
                None if self.ea_over_datasheet_static is None else round(self.ea_over_datasheet_static, 3)
            ),
            "r_squared": None if self.r_squared is None else round(self.r_squared, 4),
            "ea_stderr_n": None if self.ea_stderr_n is None else round(self.ea_stderr_n, 1),
            "n_points": self.n_points,
            "notes": list(self.notes),
        }


def _axis_mass_kg(assembly: AssemblyModel, axis: str, moving_mass_kg: float | None) -> float:
    if moving_mass_kg is not None:
        return float(moving_mass_kg)
    return float(assembly.x_moving_mass_kg if axis.upper() == "X" else assembly.y_moving_mass_kg)


def identify_belt_from_position_sweep(
    assembly: AssemblyModel,
    axis: str,
    points: list[tuple[float, float, float]],
    moving_mass_kg: float | None = None,
) -> BeltIdentification:
    """Fit ``1 / (m w^2) = C_0 + G(u, v) / EA`` to one axis measured at several positions.

    ``points`` are ``(u_rel, v_rel, freq_hz)`` with positions as fractions of X and Y travel.
    Needs at least three positions whose geometry factors differ; ``C_0`` is taken as position
    independent, so use positions that move the belt branches (not just the frame load path).
    """
    if len(points) < 3:
        raise ValueError("position sweep needs at least 3 (u_rel, v_rel, freq_hz) points")
    m = _axis_mass_kg(assembly, axis, moving_mass_kg)
    g = np.array([cord_geometry_factor_m(assembly, axis, u, v) for u, v, _ in points], dtype=float)
    y = np.array([axis_compliance_m_per_n(f, m) for _, _, f in points], dtype=float)
    spread = float((g.max() - g.min()) / max(g.mean(), 1e-12))
    notes: list[str] = []
    if spread < 0.05:
        notes.append(
            f"Geometry factor varies only {100.0 * spread:.1f}% across these positions; "
            "measure nearer the travel limits for a usable fit."
        )
    a_mat = np.column_stack([np.ones_like(g), g])
    coef, *_ = np.linalg.lstsq(a_mat, y, rcond=None)
    c0, inv_ea = float(coef[0]), float(coef[1])
    resid = y - a_mat @ coef
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0.0 else 1.0
    if inv_ea <= 0.0:
        raise ValueError(
            "frequency does not fall as the belt branches lengthen: the belt is not the "
            "position-dependent compliance in these measurements"
        )
    ea = 1.0 / inv_ea
    ea_stderr = None
    dof = len(points) - 2
    if dof > 0:
        sigma2 = float(np.sum(resid**2)) / dof
        cov = sigma2 * np.linalg.inv(a_mat.T @ a_mat)
        ea_stderr = math.sqrt(max(float(cov[1, 1]), 0.0)) * ea * ea
    if c0 < 0.0:
        notes.append("Fitted non-belt compliance is negative; check the moving mass and positions.")
    belt_c = float(np.mean(g)) * inv_ea
    static = float(assembly.spec.belt_for_axis(axis).static_stiffness_ea_n)
    return BeltIdentification(
        method="position_sweep",
        axis=axis.upper(),
        ea_in_place_n=ea,
        other_compliance_um_per_n=c0 * 1e6,
        belt_share_pct=100.0 * belt_c / max(belt_c + c0, 1e-18),
        ea_over_datasheet_static=ea / static if static > 0.0 else None,
        r_squared=r2,
        ea_stderr_n=ea_stderr,
        n_points=len(points),
        notes=notes,
    )


def belt_share_from_swap(freq_a_hz: float, freq_b_hz: float, ea_ratio_b_over_a: float) -> float:
    """Fraction of axis compliance that scales with belt stiffness, from a belt swap.

    Same machine, tension and position; belt B is ``rho = EA_B / EA_A`` times as stiff:
    ``(f_A / f_B)^2 = 1 - s (1 - 1 / rho)`` gives the share ``s`` carried by belt A.
    """
    rho = float(ea_ratio_b_over_a)
    if abs(1.0 - 1.0 / rho) < 1e-9:
        raise ValueError("belt swap needs two belts of different stiffness")
    return (1.0 - (float(freq_a_hz) / float(freq_b_hz)) ** 2) / (1.0 - 1.0 / rho)


def identify_belt_from_swap(
    assembly: AssemblyModel,
    axis: str,
    freq_a_hz: float,
    freq_b_hz: float,
    ea_ratio_b_over_a: float,
    u_rel: float | None = None,
    v_rel: float | None = None,
    moving_mass_kg: float | None = None,
) -> BeltIdentification:
    """In-place stiffness of belt A from the resonance with belt A and with a stiffer belt B."""
    share = belt_share_from_swap(freq_a_hz, freq_b_hz, ea_ratio_b_over_a)
    notes: list[str] = []
    if not 0.0 < share <= 1.0:
        notes.append(
            f"Belt share {share:.2f} is outside 0-1: the assumed stiffness ratio or one of the "
            "frequencies is inconsistent with a pure belt change."
        )
    m = _axis_mass_kg(assembly, axis, moving_mass_kg)
    c_tot = axis_compliance_m_per_n(freq_a_hz, m)
    g = cord_geometry_factor_m(assembly, axis, u_rel, v_rel)
    belt_c = max(share, 1e-9) * c_tot
    ea = g / belt_c
    static = float(assembly.spec.belt_for_axis(axis).static_stiffness_ea_n)
    return BeltIdentification(
        method="belt_swap",
        axis=axis.upper(),
        ea_in_place_n=ea,
        other_compliance_um_per_n=(c_tot - belt_c) * 1e6,
        belt_share_pct=100.0 * share,
        ea_over_datasheet_static=ea / static if static > 0.0 else None,
        n_points=2,
        notes=notes,
    )


def belt_stiffness_ratio_from_tension_sweep(
    freq_low_tension_hz: float, freq_high_tension_hz: float, belt_share_at_high_tension: float
) -> float:
    """``EA(T_low) / EA(T_high)`` from the axis resonance at two tensions on one machine.

    With belt share ``s`` at the higher tension, ``(f_hi / f_lo)^2 = 1 + s (EA_hi / EA_lo - 1)``.
    """
    s = float(belt_share_at_high_tension)
    if not 0.0 < s <= 1.0:
        raise ValueError("belt share must be within (0, 1]")
    ratio_hi_over_lo = 1.0 + ((float(freq_high_tension_hz) / float(freq_low_tension_hz)) ** 2 - 1.0) / s
    return 1.0 / max(ratio_hi_over_lo, 1e-9)


# ---------------------------------------------------------------------------
# Bench Campaign Identification: Two-Length Belt Rig, +50 g Mass-Delta & 4 s Welch PSD
# ---------------------------------------------------------------------------


@dataclass
class TwoLengthBeltRigResult:
    """Separated pure belt dynamic rigidity EA_dyn, loss factor tan(delta), and clamp compliance."""

    ea_dyn_n: float
    clamp_compliance_m_per_n: float
    loss_factor_tan_delta: float
    r_squared: float
    n_points: int
    ea_dyn_stderr_n: float | None = None
    ea_over_static: float | None = None
    outcome_class: str = "unclassified"
    preload_n: float | None = None
    freq_hz: float | None = None
    temp_c: float | None = None
    clamp_type: str = ""
    belt_lot_id: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ea_dyn_n": round(self.ea_dyn_n, 1),
            "ea_dyn_stderr_n": None if self.ea_dyn_stderr_n is None else round(self.ea_dyn_stderr_n, 1),
            "clamp_compliance_um_per_n": round(self.clamp_compliance_m_per_n * 1e6, 4),
            "loss_factor_tan_delta": round(self.loss_factor_tan_delta, 5),
            "r_squared": round(self.r_squared, 5),
            "n_points": int(self.n_points),
            "ea_over_static": None if self.ea_over_static is None else round(self.ea_over_static, 3),
            "outcome_class": self.outcome_class,
            "preload_n": self.preload_n,
            "freq_hz": self.freq_hz,
            "temp_c": self.temp_c,
            "clamp_type": self.clamp_type,
            "belt_lot_id": self.belt_lot_id,
            "notes": list(self.notes),
        }


def identify_belt_from_two_length_rig(
    measurements: Sequence[tuple[float, float, float] | tuple[float, float, float, float]],
    *,
    ea_static_ref_n: float | None = None,
    preload_n: float | None = None,
    freq_hz: float | None = None,
    temp_c: float | None = None,
    clamp_type: str = "",
    belt_lot_id: str = "",
) -> TwoLengthBeltRigResult:
    """Separate pure dynamic belt axial rigidity ``EA_dyn`` from fixed-end clamp compliance ``C_clamp``.

    Fits complex compliance ``C*(L) = C_clamp* + L / (EA_dyn*)`` across two or more belt gauge lengths
    at matched preload, frequency, and temperature:

        Re[C*(L)]  = C_clamp + L / EA_dyn        [m/N]
        -Im[C*(L)] = C_clamp_loss + L / EA_loss  [m/N]
        tan(delta) = slope(-Im[C*]) / slope(Re[C*])

    Each element of ``measurements`` is ``(gauge_len_m, force_amp_n, disp_amp_m)`` (quasi-static,
    phase = 0) or ``(gauge_len_m, force_amp_n, disp_amp_m, phase_rad)`` where positive ``phase_rad``
    means displacement lags applied dynamic force.
    """
    if len(measurements) < 2:
        raise ValueError("two-length belt rig identification requires at least 2 measurements")

    lengths: list[float] = []
    c_real: list[float] = []
    c_loss: list[float] = []
    for row in measurements:
        if len(row) == 3:
            l_m, f_n, d_m = row
            phi = 0.0
        elif len(row) == 4:
            l_m, f_n, d_m, phi = row
        else:
            raise ValueError("each measurement must be (gauge_len_m, force_n, disp_m[, phase_rad])")
        l_f = float(l_m)
        f_f = float(f_n)
        d_f = float(d_m)
        phi_f = float(phi)
        if l_f <= 0.0 or f_f <= 0.0 or d_f < 0.0:
            raise ValueError("gauge_len_m and force_n must be positive; disp_m must be non-negative")
        c_mag = d_f / f_f
        lengths.append(l_f)
        c_real.append(c_mag * math.cos(phi_f))
        c_loss.append(c_mag * math.sin(phi_f))

    l_arr = np.asarray(lengths, dtype=float)
    if float(l_arr.max() - l_arr.min()) < 1e-4:
        raise ValueError("measurements must span at least two distinct gauge lengths")

    cr_arr = np.asarray(c_real, dtype=float)
    ci_arr = np.asarray(c_loss, dtype=float)
    a_mat = np.column_stack([np.ones_like(l_arr), l_arr])
    coef_r, *_ = np.linalg.lstsq(a_mat, cr_arr, rcond=None)
    c_clamp = float(coef_r[0])
    inv_ea = float(coef_r[1])
    if inv_ea <= 0.0:
        raise ValueError("measured compliance does not grow with belt length (non-positive slope)")
    ea_dyn = 1.0 / inv_ea

    resid = cr_arr - a_mat @ coef_r
    ss_tot = float(np.sum((cr_arr - cr_arr.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0.0 else 1.0

    ea_stderr: float | None = None
    dof = len(lengths) - 2
    if dof > 0:
        sigma2 = float(np.sum(resid**2)) / dof
        cov = sigma2 * np.linalg.inv(a_mat.T @ a_mat)
        ea_stderr = math.sqrt(max(float(cov[1, 1]), 0.0)) * ea_dyn * ea_dyn

    coef_i, *_ = np.linalg.lstsq(a_mat, ci_arr, rcond=None)
    inv_ea_loss = float(coef_i[1])
    tan_delta = max(0.0, inv_ea_loss / inv_ea)

    notes: list[str] = []
    if c_clamp < 0.0:
        notes.append("Fitted clamp compliance is negative; verify zero-drift and gauge-length datum.")
    if float(l_arr.max() / l_arr.min()) < 2.0:
        notes.append("Gauge length ratio L_max / L_min < 2; wider length separation reduces clamp/cord covariance.")

    ea_ratio: float | None = None
    outcome = "unclassified"
    if ea_static_ref_n is not None and float(ea_static_ref_n) > 0.0:
        ea_ratio = ea_dyn / float(ea_static_ref_n)
        c_clamp_um = c_clamp * 1e6
        if ea_ratio >= 1.55:
            outcome = "C_viscoelastic_stiffening"
        elif c_clamp_um >= 10.0:
            outcome = "B_clamp_dominated"
        elif ea_ratio <= 1.38 and c_clamp_um < 5.0:
            outcome = "A_costello_clean"
        else:
            outcome = "intermediate_split"

    return TwoLengthBeltRigResult(
        ea_dyn_n=ea_dyn,
        clamp_compliance_m_per_n=c_clamp,
        loss_factor_tan_delta=tan_delta,
        r_squared=r2,
        n_points=len(lengths),
        ea_dyn_stderr_n=ea_stderr,
        ea_over_static=ea_ratio,
        outcome_class=outcome,
        preload_n=preload_n,
        freq_hz=freq_hz,
        temp_c=temp_c,
        clamp_type=clamp_type,
        belt_lot_id=belt_lot_id,
        notes=notes,
    )


def identify_belt_rig_from_csv(
    csv_text: str,
    *,
    ea_static_ref_n: float | None = None,
) -> list[TwoLengthBeltRigResult]:
    """Parse Test 2 bench CSV rows and fit each ``(belt_lot_id, clamp_type, preload_n, freq_hz, temp_c)`` group.

    Expected columns: ``gauge_len_m``, ``force_n``, ``disp_m``, plus optional ``phase_rad``,
    ``preload_n``, ``freq_hz``, ``temp_c``, ``clamp_type``, ``belt_lot_id``.
    """
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    groups: dict[
        tuple[str, str, float | None, float | None, float | None],
        list[tuple[float, float, float, float]],
    ] = {}
    for row in reader:
        if not row or not row.get("gauge_len_m"):
            continue
        lot = str(row.get("belt_lot_id") or "").strip()
        clamp = str(row.get("clamp_type") or "").strip()
        preload = float(row["preload_n"]) if row.get("preload_n") not in (None, "") else None
        freq = float(row["freq_hz"]) if row.get("freq_hz") not in (None, "") else None
        temp = float(row["temp_c"]) if row.get("temp_c") not in (None, "") else None
        phase = float(row["phase_rad"]) if row.get("phase_rad") not in (None, "") else 0.0
        key = (lot, clamp, preload, freq, temp)
        groups.setdefault(key, []).append(
            (float(row["gauge_len_m"]), float(row["force_n"]), float(row["disp_m"]), phase)
        )

    results: list[TwoLengthBeltRigResult] = []
    for (lot, clamp, preload, freq, temp), pts in groups.items():
        results.append(
            identify_belt_from_two_length_rig(
                pts,
                ea_static_ref_n=ea_static_ref_n,
                preload_n=preload,
                freq_hz=freq,
                temp_c=temp,
                clamp_type=clamp,
                belt_lot_id=lot,
            )
        )
    return results


@dataclass
class MassDeltaModalResult:
    """Modal stiffness and effective inertia inverted from a known added test mass (no mass assumption)."""

    f_base_hz: float
    f_added_hz: float
    delta_mass_kg: float
    k_eff_n_per_m: float
    m_eff_kg: float
    k_eff_rel_unc_pct: float
    m_eff_rel_unc_pct: float
    freq_shift_hz: float
    freq_uncertainty_hz: float
    resolvable_with_window: bool

    def to_dict(self) -> dict:
        return {
            "f_base_hz": round(self.f_base_hz, 3),
            "f_added_hz": round(self.f_added_hz, 3),
            "delta_mass_g": round(self.delta_mass_kg * 1e3, 2),
            "freq_shift_hz": round(self.freq_shift_hz, 3),
            "k_eff_n_per_mm": round(self.k_eff_n_per_m * 1e-3, 3),
            "m_eff_g": round(self.m_eff_kg * 1e3, 2),
            "k_eff_rel_unc_pct": round(self.k_eff_rel_unc_pct, 2),
            "m_eff_rel_unc_pct": round(self.m_eff_rel_unc_pct, 2),
            "freq_uncertainty_hz": round(self.freq_uncertainty_hz, 4),
            "resolvable_with_window": bool(self.resolvable_with_window),
        }


def identify_modal_stiffness_from_mass_delta(
    f_base_hz: float,
    f_added_hz: float,
    delta_mass_kg: float,
    *,
    freq_uncertainty_hz: float = 0.25,
) -> MassDeltaModalResult:
    """Invert true modal stiffness ``k_eff`` and modal mass ``m_eff`` from a bolted ``+delta_mass_kg`` shift.

    Uses exact SDOF perturbation identities (independent of assumed carriage/gantry mass):

        k_eff = delta_m / (omega_2^-2 - omega_1^-2)   [N/m]
        m_eff = delta_m / ((f_1 / f_2)^2 - 1)         [kg]

    Propagates independent frequency measurement uncertainty ``sigma_f = freq_uncertainty_hz``
    (default 0.25 Hz for a 4.0 s offline Welch window vs 1.5625 Hz for Klipper's 0.5 s window).
    """
    f1 = float(f_base_hz)
    f2 = float(f_added_hz)
    dm = float(delta_mass_kg)
    sf = max(float(freq_uncertainty_hz), 0.0)
    if f1 <= 0.0 or f2 <= 0.0 or dm <= 0.0:
        raise ValueError("f_base_hz, f_added_hz, and delta_mass_kg must be positive")
    if f2 >= f1:
        raise ValueError("adding mass must reduce resonance frequency (f_added_hz < f_base_hz)")

    w1 = 2.0 * math.pi * f1
    w2 = 2.0 * math.pi * f2
    denom_k = (1.0 / (w2 * w2)) - (1.0 / (w1 * w1))
    k_eff = dm / denom_k
    r2 = (f1 / f2) ** 2
    m_eff = dm / (r2 - 1.0)

    # First-order uncertainty propagation for independent sigma_f on f1 and f2:
    # dk/df1 = k_eff * (-2 / (f1^3 * (1/f2^2 - 1/f1^2))), dk/df2 = k_eff * (2 / (f2^3 * (1/f2^2 - 1/f1^2)))
    inv_diff = (1.0 / (f2 * f2)) - (1.0 / (f1 * f1))
    rel_dk = (2.0 * sf / inv_diff) * math.hypot(1.0 / (f1**3), 1.0 / (f2**3))
    # dm_eff / m_eff = (2 * r2 / (r2 - 1)) * sqrt((sf/f1)^2 + (sf/f2)^2)
    rel_dm = (2.0 * r2 / (r2 - 1.0)) * sf * math.hypot(1.0 / f1, 1.0 / f2)
    df = f1 - f2

    return MassDeltaModalResult(
        f_base_hz=f1,
        f_added_hz=f2,
        delta_mass_kg=dm,
        k_eff_n_per_m=k_eff,
        m_eff_kg=m_eff,
        k_eff_rel_unc_pct=100.0 * rel_dk,
        m_eff_rel_unc_pct=100.0 * rel_dm,
        freq_shift_hz=df,
        freq_uncertainty_hz=sf,
        resolvable_with_window=df >= 3.0 * sf,
    )


@dataclass
class WelchPeakResult:
    """High-resolution offline Welch PSD peak & half-power damping estimate (pure NumPy, WASM-safe)."""

    peak_freq_hz: float
    df_hz: float
    nfft: int
    n_segments: int
    window_sec: float
    half_power_damping_ratio: float | None
    freqs_hz: np.ndarray
    psd: np.ndarray

    def to_dict(self) -> dict:
        return {
            "peak_freq_hz": round(self.peak_freq_hz, 4),
            "df_hz": round(self.df_hz, 4),
            "nfft": int(self.nfft),
            "n_segments": int(self.n_segments),
            "window_sec": round(self.window_sec, 3),
            "half_power_damping_ratio": (
                None if self.half_power_damping_ratio is None else round(self.half_power_damping_ratio, 4)
            ),
        }


def compute_high_res_welch_peak(
    signal: Sequence[float] | np.ndarray,
    sample_rate_hz: float,
    *,
    window_sec: float = 4.0,
    f_min_hz: float = 10.0,
    f_max_hz: float = 200.0,
) -> WelchPeakResult:
    """Compute a Hann-windowed 50%-overlap offline Welch PSD peak (default 4.0 s -> df <= 0.25 Hz).

    Unlike Klipper's 0.5 s power-of-two window (df = 1.5625 Hz at 1600/3200 Hz), a 4.0 s window
    resolves sub-Hz shifts needed for +50 g mass perturbations and multi-position belt sweeps.
    Uses exact segment length ``round(sample_rate_hz * window_sec)`` (zero-padded only if the
    whole signal is shorter than one window) so ``df_hz = sample_rate_hz / nfft`` equals ``1 / window_sec``.
    """
    x = np.asarray(signal, dtype=float)
    fs = float(sample_rate_hz)
    if x.ndim != 1 or len(x) < 16 or fs <= 0.0:
        raise ValueError("signal must be a 1D array with >= 16 samples and positive sample_rate_hz")
    win_s = max(float(window_sec), 0.1)
    nperseg = max(16, int(round(fs * win_s)))
    if nperseg > len(x):
        nperseg = len(x)
    nfft = max(nperseg, int(round(fs * win_s)))
    step = max(1, nperseg // 2)
    win = np.hanning(nperseg)
    win_norm = float(np.sum(win * win)) * fs

    n_seg = 0
    acc_psd = np.zeros(nfft // 2 + 1, dtype=float)
    for start in range(0, len(x) - nperseg + 1, step):
        seg = x[start : start + nperseg]
        seg = (seg - float(np.mean(seg))) * win
        spec = np.fft.rfft(seg, n=nfft)
        acc_psd += (spec.real * spec.real + spec.imag * spec.imag) / max(win_norm, 1e-30)
        n_seg += 1
    if n_seg == 0:
        seg = (x - float(np.mean(x))) * np.hanning(len(x))
        spec = np.fft.rfft(seg, n=nfft)
        acc_psd += (spec.real * spec.real + spec.imag * spec.imag) / max(float(np.sum(np.hanning(len(x)) ** 2)) * fs, 1e-30)
        n_seg = 1
    psd = acc_psd / n_seg
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    df_hz = fs / nfft

    mask = (freqs >= float(f_min_hz)) & (freqs <= float(f_max_hz))
    if not np.any(mask):
        raise ValueError("no PSD frequency bins fall inside [f_min_hz, f_max_hz]")
    idx_band = np.flatnonzero(mask)
    peak_local = int(np.argmax(psd[idx_band]))
    pk = int(idx_band[peak_local])
    peak_f = float(freqs[pk])
    peak_p = float(psd[pk])

    # Half-power (-3 dB, P = peak / 2) bandwidth damping estimate zeta = (f_hi - f_lo) / (2 * f_peak)
    zeta_hp: float | None = None
    if peak_p > 0.0:
        half = 0.5 * peak_p
        lo_f: float | None = None
        for j in range(pk, int(idx_band[0]), -1):
            if psd[j - 1] <= half <= psd[j]:
                denom = max(float(psd[j] - psd[j - 1]), 1e-30)
                t = (half - float(psd[j - 1])) / denom
                lo_f = float(freqs[j - 1] + t * (freqs[j] - freqs[j - 1]))
                break
        hi_f: float | None = None
        for j in range(pk, int(idx_band[-1])):
            if psd[j + 1] <= half <= psd[j]:
                denom = max(float(psd[j] - psd[j + 1]), 1e-30)
                t = (float(psd[j]) - half) / denom
                hi_f = float(freqs[j] + t * (freqs[j + 1] - freqs[j]))
                break
        if lo_f is not None and hi_f is not None and hi_f > lo_f and peak_f > 0.0:
            zeta_hp = (hi_f - lo_f) / (2.0 * peak_f)

    return WelchPeakResult(
        peak_freq_hz=peak_f,
        df_hz=df_hz,
        nfft=nfft,
        n_segments=n_seg,
        window_sec=nperseg / fs,
        half_power_damping_ratio=zeta_hp,
        freqs_hz=freqs,
        psd=psd,
    )


def parse_raw_adxl_csv(
    csv_text: str,
    *,
    axis: str = "auto",
) -> tuple[np.ndarray, float, str]:
    """Parse a raw Klipper ADXL345/LIS2DW time-series CSV (`#time,accel_x,accel_y,accel_z`).

    Returns ``(signal, sample_rate_hz, selected_axis)``. When ``axis == "auto"``, selects
    the accelerometer axis (`x`, `y`, or `z`) with the largest RMS dynamic amplitude;
    ``axis == "rss"`` returns the Euclidean norm of the demeaned 3-axis acceleration vector.
    """
    ax_req = str(axis or "auto").strip().lower()
    if ax_req not in ("auto", "x", "y", "z", "rss"):
        raise ValueError("axis must be one of: auto, x, y, z, rss")

    time_aliases = {"time", "t", "timestamp", "time_s", "sec"}
    axis_aliases = {
        "x": {"accel_x", "x", "ax", "a_x"},
        "y": {"accel_y", "y", "ay", "a_y"},
        "z": {"accel_z", "z", "az", "a_z"},
    }

    lines = csv_text.splitlines()
    header_idx: int | None = None
    cols: list[str] = []
    delim = ","
    for idx, raw in enumerate(lines):
        s = raw.strip()
        if not s:
            continue
        cand = s.lstrip("#").strip()
        if not cand:
            continue
        for d in (",", ";", "\t"):
            if d in cand:
                delim = d
                break
        parsed = [c.strip().lower() for c in next(csv.reader([cand], delimiter=delim))]
        if any(c in time_aliases for c in parsed) and any(
            c in alias for alias in axis_aliases.values() for c in parsed
        ):
            header_idx = idx
            cols = parsed
            break

    if header_idx is None:
        raise ValueError("Could not find raw ADXL CSV header (expected time,accel_x,accel_y,accel_z)")

    t_col = next(i for i, c in enumerate(cols) if c in time_aliases)
    ax_cols: dict[str, int] = {}
    for k, aliases in axis_aliases.items():
        for i, c in enumerate(cols):
            if c in aliases:
                ax_cols[k] = i
                break
    if not ax_cols:
        raise ValueError("No acceleration columns found in raw ADXL CSV")

    times: list[float] = []
    series: dict[str, list[float]] = {k: [] for k in ax_cols}
    for row in csv.reader(lines[header_idx + 1 :], delimiter=delim):
        if not row or row[0].strip().startswith("#"):
            continue
        try:
            t_val = float(row[t_col].strip())
            vals = {k: float(row[idx].strip()) for k, idx in ax_cols.items()}
        except (ValueError, IndexError):
            continue
        if not math.isfinite(t_val) or not all(math.isfinite(v) for v in vals.values()):
            continue
        times.append(t_val)
        for k, v in vals.items():
            series[k].append(v)

    if len(times) < 32:
        raise ValueError(f"Raw ADXL CSV has too few samples ({len(times)} < 32)")

    t_arr = np.asarray(times, dtype=float)
    dt = np.diff(t_arr)
    dt_pos = dt[dt > 0.0]
    if len(dt_pos) == 0:
        raise ValueError("Raw ADXL CSV timestamps are not strictly increasing")
    fs = 1.0 / float(np.median(dt_pos))

    arrays = {k: np.asarray(v, dtype=float) for k, v in series.items()}
    if ax_req == "rss":
        sq = np.zeros(len(times), dtype=float)
        for arr in arrays.values():
            centered = arr - float(np.mean(arr))
            sq += centered * centered
        return np.sqrt(sq), fs, "rss"

    if ax_req == "auto":
        selected = max(arrays.keys(), key=lambda k: float(np.var(arrays[k])))
    else:
        if ax_req not in arrays:
            raise ValueError(f"Requested axis '{ax_req}' not present in CSV columns: {sorted(arrays)}")
        selected = ax_req
    return arrays[selected], fs, selected


def identify_modal_stiffness_from_adxl_csvs(
    base_csv_text: str,
    added_csv_text: str,
    delta_mass_kg: float,
    *,
    axis: str = "auto",
    window_sec: float = 4.0,
    f_min_hz: float = 10.0,
    f_max_hz: float = 200.0,
) -> tuple[MassDeltaModalResult, WelchPeakResult, WelchPeakResult, str]:
    """Invert modal ``k_eff`` & ``m_eff`` directly from two raw Klipper ADXL CSVs using a 4 s Welch PSD."""
    sig_b, fs_b, sel_axis = parse_raw_adxl_csv(base_csv_text, axis=axis)
    # Lock added-mass CSV onto the exact same axis chosen for baseline
    sig_a, fs_a, _ = parse_raw_adxl_csv(added_csv_text, axis=sel_axis)
    wp_b = compute_high_res_welch_peak(
        sig_b, fs_b, window_sec=window_sec, f_min_hz=f_min_hz, f_max_hz=f_max_hz
    )
    wp_a = compute_high_res_welch_peak(
        sig_a, fs_a, window_sec=window_sec, f_min_hz=f_min_hz, f_max_hz=f_max_hz
    )
    res = identify_modal_stiffness_from_mass_delta(
        wp_b.peak_freq_hz,
        wp_a.peak_freq_hz,
        delta_mass_kg,
        freq_uncertainty_hz=max(wp_b.df_hz, wp_a.df_hz),
    )
    return res, wp_b, wp_a, sel_axis

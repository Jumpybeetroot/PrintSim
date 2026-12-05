"""Physics invariants every printer model must satisfy (``printsim check --physics``).

The asset contracts (``cad_assets/contracts.py``) check that hardware is the right way up. These
check that the *solved model* makes physical sense, for any spec, without knowing what the right
answer is. Each invariant is something physics guarantees, so a failure is a defect in the model
or in the reported numbers, never a matter of calibration:

* **Structure** (assembled K, M; no evaluation needed): symmetric matrices, every element stores
  no energy under rigid-body motion, positive-definite stiffness, isotropic and conserved mass,
  gravity moves the nozzle down, inertial loads do positive work.
* **Report**: every number finite, compliance and energy shares sum to 100 %, the whole machine
  is never stiffer than its own toolhead chain, results inside wide plausibility bands.
* **Perturbation** (re-solves the model): more toolhead mass never raises a frequency, more belt
  tension never lowers one, deflection is linear in acceleration, a mirrored toolhead position
  gives the same response on a symmetric load path.

What these do NOT catch is a wrong-but-plausible constant; only the measured-machine benchmark
(``printsim shaper-benchmark``) does.

Imports the solvers lazily; not reachable from ``wasm_dispatch.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from printsim.cad_assets.contracts import ContractCheck

_DOC = "docs/CAD_AND_FEA_PITFALLS.md §7"

# --- Tolerances -----------------------------------------------------------------------------
SYMMETRY_TOL = 1e-9  # |A - A^T| / max|diag A|; shipped examples: <= 1e-18
RIGID_BODY_TOL = 1e-6  # |Ke R| / max|diag Ke| per element; shipped examples: <= 1e-13
PIVOT_RATIO_FLOOR = 1e-14  # (min/max Cholesky pivot of K_ff)^2, ~1/cond; shipped examples: >= 7e-13
MASS_TOL = 1e-6  # relative
SHARE_SUM_TOL_PCT = 1.0  # reported shares are rounded to 0.1 %
STAGE_COMPOSE_TOL = 0.02  # displayed stage stiffnesses (rounded to 0.1 N/mm) in series vs tip stiffness
FREQ_SLACK = 0.002  # a perturbation may move a frequency the "wrong" way by 0.2 % (rounding)
MIRROR_TOL = 0.01  # shipped examples: <= 0.16 %
LINEARITY_TOL = 1e-6
# Drawn-vs-solved nozzle. XY allows the 1.5 mm probe Y shift the solvers apply and the Studio
# does not draw; Z allows a hotend a few mm longer or shorter than the preset assumed.
DRAWN_SOLVED_XY_TOL_MM = 2.0
DRAWN_SOLVED_Z_TOL_MM = 3.0

# Wide plausibility bands. The 42 measured machines span 44-186 Hz (X) and 30-132 Hz (Y); the
# bands are ~0.3x / 2x that, so they only catch results that are wrong by a unit or a factor.
PLAUSIBLE: dict[str, tuple[float, float]] = {
    "shaper_effective_freq_hz": (10.0, 400.0),
    "fundamental_freq_hz": (5.0, 500.0),
    "toolhead_stiffness_n_per_mm": (2.0, 20000.0),
    "recommended_max_accel_mm_s2": (200.0, 500000.0),
    "frame_damping_ratio": (0.001, 0.5),
    "gravity_sag_toolhead_um": (0.0, 2000.0),
    "x_moving_mass_kg": (0.03, 10.0),
    "total_mass_kg": (1.0, 200.0),
}


def _rec(out: list[ContractCheck], target: str, name: str, ok: bool, measured: Any, expected: str,
         detail: str = "") -> None:
    out.append(ContractCheck(name, target, "pass" if ok else "fail", measured, expected, detail, _DOC))


def _rigid_body_modes(assembly, n_dof: int) -> np.ndarray:
    """Six rigid-body vectors of the assembly (translations, then rotations about the origin)."""
    modes = np.zeros((n_dof, 6), dtype=float)
    for i, node in enumerate(assembly.nodes):
        p = np.asarray(node.position_m, dtype=float)
        for k in range(3):
            e = np.zeros(3)
            e[k] = 1.0
            modes[6 * i + k, k] = 1.0
            modes[6 * i : 6 * i + 3, 3 + k] = np.cross(e, p)
            modes[6 * i + 3 + k, 3 + k] = 1.0
    return modes  # superelement internal coordinates stay zero under rigid motion


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


def check_structure_invariants(spec, target: str, assembly=None) -> list[ContractCheck]:
    """Invariants of the assembled K and M (one assembly, three static solves)."""
    from scipy.linalg import cho_factor

    from printsim.fea.beam3d import assemble_global_system
    from printsim.fea.solver import build_inertial_load_vectors, shared_factorized_solver
    from printsim.geometry import build_assembly
    from printsim.schema.overrides import resolve_frame_feet

    out: list[ContractCheck] = []
    asm = assembly if assembly is not None else build_assembly(spec)
    nmap = asm.node_map

    # --- topology
    ids = [n.id for n in asm.nodes]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    bad_pos = [n.id for n in asm.nodes if not np.all(np.isfinite(n.position_m))]
    dangling = [m.id for m in asm.members if m.start_id not in nmap or m.end_id not in nmap]
    zero_len = [m.id for m in asm.members if m.id not in dangling and m.length_m(nmap) < 1e-6]
    _rec(out, target, "topology_well_formed", not (dupes or bad_pos or dangling or zero_len),
         {"duplicate_node_ids": dupes, "non_finite_positions": bad_pos, "dangling_members": dangling,
          "zero_length_members": zero_len} if (dupes or bad_pos or dangling or zero_len) else None,
         "unique node ids, finite positions, every member joins two existing nodes at least 1 um apart")
    if dupes or bad_pos or dangling:
        return out

    system = assemble_global_system(asm)
    K, M = system.K, system.M
    n_dof = K.shape[0]
    k_scale = max(float(np.max(np.abs(np.diag(K)))), 1e-30)
    m_scale = max(float(np.max(np.abs(np.diag(M)))), 1e-30)
    sym = {"K": float(np.max(np.abs(K - K.T))) / k_scale, "M": float(np.max(np.abs(M - M.T))) / m_scale}
    _rec(out, target, "matrices_symmetric", max(sym.values()) <= SYMMETRY_TOL,
         {k: float(f"{v:.2e}") for k, v in sym.items()}, f"|A - A^T| / max|diag A| <= {SYMMETRY_TOL:g} for K and M")

    # --- every element is rigid-body invariant (elements that touch a grounded node are exempt:
    #     their rigid-body behaviour never reaches the free-free system)
    modes = _rigid_body_modes(asm, n_dof)
    grounded = {i for i, n in enumerate(asm.nodes) if n.fixed or n.pinned}
    offenders: list[dict[str, Any]] = []
    families = (
        ("member", system.member_blocks, asm.members),
        ("shell", system.shell_blocks, asm.shell_elements),
        ("spring", system.spring_blocks, asm.fastener_springs),
        ("superelement", system.superelement_blocks, asm.superelements),
    )
    checked = 0
    for kind, blocks, items in families:
        for block, item in zip(blocks, items):
            dofs, ke = block[0], block[1]
            if any((d // 6) in grounded for d in dofs if d < 6 * len(asm.nodes)):
                continue
            checked += 1
            scale = max(float(np.max(np.abs(np.diag(ke)))), 1e-30)
            resid = float(np.max(np.abs(ke @ modes[dofs]))) / scale
            if resid > RIGID_BODY_TOL:
                offenders.append({"kind": kind, "id": getattr(item, "id", getattr(item, "bay", "?")),
                                  "residual": float(f"{resid:.2e}")})
    offenders.sort(key=lambda o: -o["residual"])
    _rec(out, target, "elements_rigid_body_invariant", not offenders,
         {"offenders": offenders[:8], "elements_checked": checked} if offenders else {"elements_checked": checked},
         f"every element stores no energy under rigid-body motion (|Ke R| / max|diag Ke| <= {RIGID_BODY_TOL:g})",
         "An element between two separated nodes needs a rigid arm to each (one shared lever arm, or none, "
         "makes a rigid rotation store energy).")

    # --- positive-definite, adequately conditioned stiffness
    k_ff = system.reduced_stiffness()
    try:
        chol, _ = cho_factor(np.array(k_ff), check_finite=False)
        piv = np.abs(np.diag(chol))
        ratio = float(np.min(piv) / max(float(np.max(piv)), 1e-300)) ** 2
        _rec(out, target, "stiffness_positive_definite", ratio >= PIVOT_RATIO_FLOOR,
             {"free_dofs": int(k_ff.shape[0]), "squared_pivot_ratio": float(f"{ratio:.2e}")},
             f"K_ff has a Cholesky factor with squared min/max pivot ratio >= {PIVOT_RATIO_FLOOR:g}",
             "A near-zero pivot is a mechanism or a floating part that the solvers would regularize away.")
        spd = True
    except np.linalg.LinAlgError:
        _rec(out, target, "stiffness_positive_definite", False, {"free_dofs": int(k_ff.shape[0])},
             "K_ff is symmetric positive definite",
             "The constrained stiffness matrix is singular or indefinite: an unconstrained mechanism, a "
             "floating node, or an element with negative stiffness.")
        spd = False

    # --- mass
    m_xyz = [float(modes[:, k] @ M @ modes[:, k]) for k in range(3)]
    support = resolve_frame_feet(spec)
    bench_kg = float(support["bench_mass_kg"]) if support["bench_is_compliant"] else 0.0
    printer_kg = float(asm.total_mass_kg)
    total = printer_kg + bench_kg
    iso = max(m_xyz) - min(m_xyz) <= MASS_TOL * max(max(m_xyz), 1e-12)
    _rec(out, target, "mass_isotropic_and_conserved",
         iso and min(m_xyz) > 0.0 and abs(m_xyz[0] - total) <= MASS_TOL * max(total, 1e-12),
         {"mass_x_y_z_kg": [round(v, 6) for v in m_xyz], "assembly_total_mass_kg": round(printer_kg, 6),
          "support_mass_kg": round(bench_kg, 6), "dynamic_total_mass_kg": round(total, 6)},
         "translating the model in X, Y or Z mobilises the mass of the printer and its modeled support",
         "Mass missing from one direction, or a part counted in the report but absent from the mass matrix.")
    th_ids = {asm.toolhead_mount_base_node_id, asm.toolhead_cog_node_id, asm.nozzle_node_id}
    th_sum = float(sum(nmap[i].lumped_mass_kg for i in th_ids if i in nmap))
    _rec(out, target, "toolhead_mass_conserved",
         abs(th_sum - float(asm.toolhead_moving_mass_kg)) <= MASS_TOL * max(th_sum, 1e-12),
         {"carriage_cog_nozzle_kg": round(th_sum, 6), "toolhead_moving_mass_kg": round(float(asm.toolhead_moving_mass_kg), 6)},
         "carriage (or effector) + CoG + nozzle node masses equal the reported toolhead moving mass")

    # --- loads
    if spd:
        solve = shared_factorized_solver(system)
        f_x, f_y, _, _ = build_inertial_load_vectors(asm, system.node_idx, n_dof, 5.0)
        u_x, u_y, u_g = solve(f_x), solve(f_y), solve(system.F_grav)
        work = {"x": float(f_x @ u_x), "y": float(f_y @ u_y), "gravity": float(system.F_grav @ u_g)}
        _rec(out, target, "loads_do_positive_work", all(math.isfinite(w) and w > 0.0 for w in work.values()),
             {k: float(f"{v:.3e}") for k, v in work.items()},
             "F . u > 0 for the X-acceleration, Y-acceleration and gravity load cases")
        noz_z_um = float(u_g[6 * system.node_idx[asm.nozzle_node_id] + 2]) * 1e6
        _rec(out, target, "gravity_moves_nozzle_down", math.isfinite(noz_z_um) and noz_z_um < 0.0,
             {"nozzle_z_um": round(noz_z_um, 3)}, "nozzle Z displacement under gravity is negative")

    # --- toolhead geometry
    base, noz, cog = nmap[asm.toolhead_node_id], nmap[asm.nozzle_node_id], nmap[asm.toolhead_cog_node_id]
    geo = {"nozzle_below_x_beam_mm": round(float(base.position_m[2] - noz.position_m[2]) * 1e3, 2),
           "nozzle_below_cog_mm": round(float(cog.position_m[2] - noz.position_m[2]) * 1e3, 2)}
    _rec(out, target, "nozzle_is_lowest_toolhead_node",
         geo["nozzle_below_x_beam_mm"] > 0.0 and geo["nozzle_below_cog_mm"] >= 0.0, geo,
         "the nozzle is below the X beam / effector node and not above the centre of gravity")
    # Drawn = solved: the Studio seats the CAD toolhead on the carriage bolt face and hangs the
    # hotend from Port 1; the solvers use the nozzle node. Both must describe the same nozzle.
    from printsim.geometry._builder_toolhead import toolhead_visual_placement

    placement = toolhead_visual_placement(spec)
    if placement is not None:
        gap = [float(v) for v in placement["drawn_minus_solved_nozzle_mm"]]
        xy_gap, z_gap = math.hypot(gap[0], gap[1]), abs(gap[2])
        _rec(out, target, "drawn_nozzle_matches_solved_nozzle",
             xy_gap <= DRAWN_SOLVED_XY_TOL_MM and z_gap <= DRAWN_SOLVED_Z_TOL_MM,
             {"drawn_nozzle_mm": placement["drawn_nozzle_from_xbeam_axis_mm"],
              "solved_nozzle_mm": placement["solved_nozzle_from_xbeam_axis_mm"],
              "xy_gap_mm": round(xy_gap, 2), "z_gap_mm": round(z_gap, 2),
              "toolhead": placement["toolhead_asset_id"], "hotend_drop_mm": placement["hotend_drop_mm"]},
             f"nozzle drawn from CAD (bolt face + Port 1 - hotend length) within {DRAWN_SOLVED_XY_TOL_MM:g} mm in XY "
             f"and {DRAWN_SOLVED_Z_TOL_MM:g} mm in Z of the solved nozzle node",
             "The Studio shows the nozzle somewhere other than where the solvers put it: nozzle_offset_mm, "
             "the Port 1 datum or the hotend length is wrong.")
    if spec.architecture != "delta":
        from printsim.geometry._builder_toolhead import legacy_toolhead_offset_hint

        hint = legacy_toolhead_offset_hint(spec)
        _rec(out, target, "toolhead_offsets_from_xbeam_centreline", hint is None, hint,
             "cog_offset_mm / nozzle_offset_mm measured from the X-beam centreline", hint or "")
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _non_finite_paths(obj: Any, path: str = "", found: list[str] | None = None) -> list[str]:
    found = found if found is not None else []
    if len(found) >= 12:
        return found
    if isinstance(obj, dict):
        for k, v in obj.items():
            _non_finite_paths(v, f"{path}.{k}" if path else str(k), found)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _non_finite_paths(v, f"{path}[{i}]", found)
    elif isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
        found.append(path)
    return found


def check_report_invariants(spec, target: str) -> list[ContractCheck]:
    """Invariants of the numbers ``evaluate_printer`` reports (one full evaluation)."""
    from printsim.engine import evaluate_printer

    out: list[ContractCheck] = []
    report = evaluate_printer(spec)
    data = report.to_dict()

    bad = _non_finite_paths(data)
    _rec(out, target, "report_all_finite", not bad, bad or None, "no NaN or infinity anywhere in the report")

    static, modal = data.get("static_fea") or {}, data.get("modal_fea") or {}
    sums: dict[str, float] = {}
    flex = static.get("toolhead_flex_breakdown") or {}
    if flex:
        sums["static.toolhead_flex_breakdown"] = sum(
            float(flex.get(k, 0.0)) for k in ("rail_and_xbeam_pct", "carriage_and_body_pct", "hotend_and_nozzle_pct"))
    for axis in ("shaper_x", "shaper_y"):
        share = (modal.get(axis) or {}).get("compliance_share_pct")
        if isinstance(share, dict) and share:
            sums[f"modal.{axis}.compliance_share_pct"] = sum(float(v) for v in share.values())
    for mode in modal.get("modes") or []:
        share = mode.get("subsystem_share_pct")
        if isinstance(share, dict) and share:
            sums[f"modal.modes[{mode.get('mode_number')}].subsystem_share_pct"] = sum(float(v) for v in share.values())
    off = {k: round(v, 2) for k, v in sums.items() if abs(v - 100.0) > SHARE_SUM_TOL_PCT}
    _rec(out, target, "shares_sum_to_100", bool(sums) and not off, off or {"share_sets_checked": len(sums)},
         f"every compliance / energy share breakdown sums to 100 % (+-{SHARE_SUM_TOL_PCT:g})")

    # The machine is the frame + gantry in series with the toolhead chain. The stage stiffnesses the
    # report shows beside the shares must describe the chain that was solved, so (a) the machine is
    # never stiffer than its toolhead stages and (b) frame + rail + body + hotend in series give the
    # tip stiffness back.
    stages = {k: float(flex[k]) for k in ("body_stiffness_n_per_mm", "rail_carriage_stiffness_n_per_mm",
                                          "hotend_stiffness_n_per_mm") if flex.get(k)}
    k_tip = flex.get("effective_tip_stiffness_n_per_mm")
    if stages and k_tip:
        chain = 1.0 / sum(1.0 / v for v in stages.values())
        subs = {s.get("id"): s.get("stiffness_n_per_mm") for s in flex.get("sub_causes") or []
                if s.get("id") in ("x_beam", "rail_carriage", "toolhead_body", "hotend_nozzle")}
        shown = [float(v) for v in subs.values() if v]
        composed = 1.0 / sum(1.0 / v for v in shown) if shown else None
        composes = composed is not None and abs(composed - float(k_tip)) <= STAGE_COMPOSE_TOL * float(k_tip)
        _rec(out, target, "machine_not_stiffer_than_toolhead_chain", float(k_tip) <= chain * 1.01 and composes,
             {"machine_xy_stiffness_n_per_mm": round(float(k_tip), 1), "toolhead_chain_n_per_mm": round(chain, 1),
              "all_stages_in_series_n_per_mm": round(composed, 1) if composed is not None else None,
              "stages_n_per_mm": {k.replace("_stiffness_n_per_mm", ""): round(v, 1) for k, v in stages.items()}},
             "whole-machine XY nozzle stiffness <= series stiffness of the reported toolhead stages, and "
             f"frame + rail + body + hotend in series reproduce it within {STAGE_COMPOSE_TOL:.0%}",
             "The stage stiffnesses shown for the toolhead are inconsistent with the solved model.")

    values = {
        "shaper_effective_freq_hz": [(modal.get(a) or {}).get("effective_freq_hz") for a in ("shaper_x", "shaper_y")],
        "fundamental_freq_hz": [modal.get("fundamental_freq_hz")],
        "toolhead_stiffness_n_per_mm": [static.get(f"toolhead_stiffness_{a}_n_per_mm") for a in "xyz"],
        "recommended_max_accel_mm_s2": [modal.get("recommended_max_accel_mm_s2")],
        "frame_damping_ratio": [modal.get("frame_damping_ratio")],
        "gravity_sag_toolhead_um": [static.get("gravity_sag_toolhead_um")],
    }
    outside = {
        name: [round(float(v), 3) for v in vals if v is not None and not (PLAUSIBLE[name][0] <= float(v) <= PLAUSIBLE[name][1])]
        for name, vals in values.items()
    }
    outside = {k: v for k, v in outside.items() if v}
    _rec(out, target, "results_plausible", not outside,
         {k: {"values": v, "band": list(PLAUSIBLE[k])} for k, v in outside.items()} or None,
         "frequencies, stiffnesses, sag, damping and acceleration inside wide physical bands",
         "A value this far out is usually a unit error or a factor-of-1000 slip, not a design property.")
    return out


# ---------------------------------------------------------------------------
# Perturbation
# ---------------------------------------------------------------------------


def _solve(spec, **build_kwargs):
    from printsim.fea.modal import solve_modal_fea
    from printsim.fea.solver import solve_static_fea
    from printsim.geometry import build_assembly

    asm = build_assembly(spec, **build_kwargs)
    return asm, solve_static_fea(asm), solve_modal_fea(asm)


def _freqs(modal) -> dict[str, float]:
    return {"shaper_x_hz": float(modal.shaper_x.effective_freq_hz), "shaper_y_hz": float(modal.shaper_y.effective_freq_hz),
            "fundamental_hz": float(modal.fundamental_freq_hz)}


def check_perturbation_invariants(spec, target: str) -> list[ContractCheck]:
    """Change one input and require the response to move the way physics says (five re-solves)."""
    from printsim.fea.solver import solve_static_fea

    out: list[ContractCheck] = []
    asm, st0, mo0 = _solve(spec)
    if mo0.shaper_x is None or mo0.shaper_y is None:
        return out
    f0 = _freqs(mo0)

    heavy = spec.model_copy(deep=True)
    heavy.toolhead.total_mass_g = float(heavy.toolhead.total_mass_g) * 1.15
    mo_h = _solve(heavy)[2]
    fh = _freqs(mo_h)
    rose = {k: {"before": round(f0[k], 2), "after": round(fh[k], 2)}
            for k in ("shaper_x_hz", "shaper_y_hz") if fh[k] > f0[k] * (1.0 + FREQ_SLACK)}
    # Added mass with unchanged stiffness cannot raise the k-th eigenvalue (Courant-Fischer), so the
    # raw spectrum is compared index by index. The reported fundamental is not compared: it is the
    # first mode that passes the reporting filters, and a vertical bounce that the heavier toolhead
    # pushes under the X/Y-coupling threshold drops out of the list, moving the "fundamental" up to
    # the next mode (voron_monolith_awd: 120.6 -> 123.0 Hz while every eigenvalue fell).
    raw0, raw_h = tuple(mo0.raw_eigen_freqs_hz), tuple(mo_h.raw_eigen_freqs_hz)
    for i, (a, b) in enumerate(zip(raw0, raw_h)):
        if b > a * (1.0 + FREQ_SLACK) and b > a + 1e-6:
            rose[f"eigen_mode_{i + 1}_hz"] = {"before": round(a, 3), "after": round(b, 3)}
    info = None
    if not rose and fh["fundamental_hz"] > f0["fundamental_hz"] * (1.0 + FREQ_SLACK):
        info = {"reported_fundamental_hz": {"before": round(f0["fundamental_hz"], 2), "after": round(fh["fundamental_hz"], 2)},
                "note": "a mode left the reported list; no eigenvalue rose"}
    _rec(out, target, "heavier_toolhead_never_raises_a_frequency", not rose and bool(raw0) and bool(raw_h), rose or info,
         "+15 % toolhead mass leaves the X/Y shaper frequencies and every eigenfrequency unchanged or lower",
         "Mass only ever lowers a natural frequency. A rise in the raw spectrum means stiffness changed with the mass input.")

    belt = getattr(getattr(spec, "gantry", None), "belt", None)
    if belt is not None and getattr(belt, "pretension_n", None):
        tight = spec.model_copy(deep=True)
        tight.gantry.belt.pretension_n = float(belt.pretension_n) * 1.25
        ft = _freqs(_solve(tight)[2])
        fell = {k: {"before": round(f0[k], 2), "after": round(ft[k], 2)}
                for k in ("shaper_x_hz", "shaper_y_hz") if ft[k] < f0[k] * (1.0 - FREQ_SLACK)}
        _rec(out, target, "tighter_belt_never_lowers_a_shaper_frequency", not fell, fell or None,
             "+25 % belt pretension leaves the X/Y shaper frequencies unchanged or higher")

    a = float(getattr(spec.kinematics, "max_accel_mm_s2", 0.0) or 5000.0)
    s1, s2 = solve_static_fea(asm, accel_mm_s2=a), solve_static_fea(asm, accel_mm_s2=2.0 * a)
    ratio = {ax: float(getattr(s2, f"accel_deflection_{ax}_um")) / max(float(getattr(s1, f"accel_deflection_{ax}_um")), 1e-30)
             for ax in ("x", "y")}
    sag = abs(float(s2.gravity_sag_toolhead_um) - float(s1.gravity_sag_toolhead_um))
    _rec(out, target, "deflection_linear_in_acceleration",
         all(abs(r - 2.0) <= 2.0 * LINEARITY_TOL for r in ratio.values()) and sag <= LINEARITY_TOL * max(abs(float(s1.gravity_sag_toolhead_um)), 1.0),
         {"deflection_ratio_at_2x_accel": {k: round(v, 8) for k, v in ratio.items()}, "gravity_sag_change_um": float(f"{sag:.2e}")},
         "doubling acceleration doubles the X and Y inertial deflection and leaves gravity sag unchanged")

    asm_l, st_l, mo_l = _solve(spec, toolhead_rel_pos=(0.3, 0.5, 0.5))
    asm_r, st_r, mo_r = _solve(spec, toolhead_rel_pos=(0.7, 0.5, 0.5))
    pairs = {
        "toolhead_stiffness_x": (st_l.toolhead_stiffness_x_n_per_mm, st_r.toolhead_stiffness_x_n_per_mm),
        "toolhead_stiffness_y": (st_l.toolhead_stiffness_y_n_per_mm, st_r.toolhead_stiffness_y_n_per_mm),
        "shaper_x_hz": (mo_l.shaper_x.effective_freq_hz, mo_r.shaper_x.effective_freq_hz),
        "shaper_y_hz": (mo_l.shaper_y.effective_freq_hz, mo_r.shaper_y.effective_freq_hz),
    }
    single_x_drive = spec.gantry.x_drive_kind == "belt" and (
        spec.architecture == "cartesian_bedslinger"
        or (spec.architecture == "box_cartesian" and spec.gantry.drive_mode != "awd")
    )
    if single_x_drive:
        from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

        # The frame is symmetric. The belt is clamped to a motor at only one end.
        del pairs["shaper_x_hz"]
        pairs["structural_x_hz"] = (mo_l.shaper_x.structural_freq_hz, mo_r.shaper_x.structural_freq_hz)
        geometry = []
        expected_geometry = []
        for position, assembly in ((0.3, asm_l), (0.7, asm_r)):
            drive = compute_drive_stiffness_details_n_per_m(assembly, "X")
            distance = drive["longest_free_span_m"]
            # Include the solver's minimum spans when an explicit routing scale
            # puts a sample inside the pulley clearance.
            near = max(position * distance, 0.05)
            far = max((2.0 - position) * distance, 0.10)
            geometry.append(drive["cord_geometry_factor_m"])
            expected_geometry.append(near * far / (near + far))
        _rec(out, target, "single_drive_return_path_matches_position", np.allclose(geometry, expected_geometry, atol=1e-12, rtol=1e-9),
             {"geometry_factors_m": geometry}, f"free-idler geometry factors at 30 % and 70 % of X travel {expected_geometry} m")
    diff = {k: round(100.0 * abs(float(l) - float(r)) / max(abs(float(l)), 1e-30), 3) for k, (l, r) in pairs.items()}
    worst = {k: v for k, v in diff.items() if v > 100.0 * MIRROR_TOL}
    _rec(out, target, "mirrored_toolhead_position_gives_same_response", not worst,
         {"difference_pct": worst} if worst else {"max_difference_pct": max(diff.values())},
         f"mirroring the toolhead between 30 % and 70 % of X travel preserves symmetric responses within {100.0 * MIRROR_TOL:g} %",
         "The frame is left-right symmetric, so a large difference points at a one-sided attachment or load.")
    return out


# ---------------------------------------------------------------------------
# What the browser actually drew
# ---------------------------------------------------------------------------

SCENE_TOL_MM = 0.5


def check_scene_against_model(scene_state: dict[str, Any], spec_data: dict[str, Any]) -> dict[str, Any]:
    """Compare the Studio viewport's reported toolhead placement with the model.

    ``scene_state`` is what ``web/src/viewport/sceneState.ts`` publishes after drawing: where the
    CAD toolhead's Port 0, the hotend mount and the nozzle tip ended up, in mm from the X-beam
    axis node. They are compared with ``toolhead_visual_placement(spec)``, the same datums
    computed independently in Python, so a placement bug in the viewport shows up as numbers
    rather than as something a person has to spot in a screenshot.

    Returns ``{"status": "pass" | "fail" | "not_applicable", ...}``.
    """
    from printsim.geometry._builder_toolhead import toolhead_visual_placement
    from printsim.schema import PrinterSpec

    th = scene_state.get("toolhead") if isinstance(scene_state, dict) else None
    if not isinstance(th, dict):
        return {"status": "not_applicable", "detail": "the viewport reported no toolhead placement"}
    if not scene_state.get("rest_pose", True):
        # A deformed pose has no rest datums to compare, but a carriage-bolted CAD toolhead must
        # still be drawn on the carriage block: the viewport reports how far apart the two bolt
        # faces are, and anything above the tolerance is the toolhead hinging off the carriage.
        face_gap = th.get("carriage_bolt_face_gap_mm")
        if isinstance(face_gap, (int, float)) and not isinstance(face_gap, bool):
            failing = ["carriage_bolt_face_gap_mm"] if float(face_gap) > SCENE_TOL_MM else []
            return {
                "status": "fail" if failing else "pass",
                "pose": "deformed",
                "tolerance_mm": SCENE_TOL_MM,
                "failing": failing,
                "gaps": {"carriage_bolt_face_gap_mm": round(float(face_gap), 3)},
                "detail": "deformed pose: only the carriage bolt face is checked; "
                          "switch to Assembly view for the placement datums",
            }
        return {"status": "not_applicable", "detail": "the viewport pose is deformed or exploded; switch to Assembly view"}
    expected = toolhead_visual_placement(PrinterSpec.model_validate(spec_data))
    if expected is None or not th.get("cad_toolhead") or th.get("port0_from_xbeam_axis_mm") is None:
        return {"status": "not_applicable",
                "detail": "no CAD toolhead seated on a front or top carriage (procedural layout)"}

    def gap(drawn: Any, want: Any) -> float:
        return float(np.linalg.norm(np.asarray(drawn, dtype=float) - np.asarray(want, dtype=float)))

    gaps = {
        "port0_mm": gap(th["port0_from_xbeam_axis_mm"], expected["port0_from_xbeam_axis_mm"]),
        "nozzle_tip_mm": gap(th["nozzle_tip_from_xbeam_axis_mm"], expected["drawn_nozzle_from_xbeam_axis_mm"]),
        "hotend_mount_mm": gap(th["hotend_mount_from_xbeam_axis_mm"], expected["hotend_mount_from_xbeam_axis_mm"]),
    }
    yaw_ok = abs(float(th.get("hotend_yaw_deg", 0.0)) - float(expected["hotend_yaw_deg"])) < 1e-6
    failing = sorted(k for k, v in gaps.items() if v > SCENE_TOL_MM)
    if not yaw_ok:
        failing.append("hotend_yaw_deg")
    return {
        "status": "fail" if failing else "pass",
        "tolerance_mm": SCENE_TOL_MM,
        "failing": failing,
        "gaps": {k: round(v, 3) for k, v in gaps.items()},
        "hotend_drop_mm": {"drawn": th.get("hotend_drop_mm"), "expected": expected["hotend_drop_mm"]},
        "hotend_yaw_deg": {"drawn": th.get("hotend_yaw_deg"), "expected": expected["hotend_yaw_deg"]},
        "drawn": {k: th.get(k) for k in ("port0_from_xbeam_axis_mm", "hotend_mount_from_xbeam_axis_mm",
                                         "nozzle_tip_from_xbeam_axis_mm")},
        "expected": {"port0_from_xbeam_axis_mm": expected["port0_from_xbeam_axis_mm"],
                     "hotend_mount_from_xbeam_axis_mm": expected["hotend_mount_from_xbeam_axis_mm"],
                     "nozzle_tip_from_xbeam_axis_mm": expected["drawn_nozzle_from_xbeam_axis_mm"]},
        "toolhead_asset_id": expected["toolhead_asset_id"],
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def check_physics_invariants(spec, name: str, perturbations: bool = True) -> list[ContractCheck]:
    """All physics invariants for one spec, reported under the target ``specs/<name>``."""
    target = f"specs/{name}"
    out = check_structure_invariants(spec, target)
    if any(c.check == "topology_well_formed" and c.status == "fail" for c in out):
        return out
    out.extend(check_report_invariants(spec, target))
    if perturbations:
        out.extend(check_perturbation_invariants(spec, target))
    return out


def check_spec_files(paths: list[Path], perturbations: bool = True) -> list[ContractCheck]:
    """Run the invariants on spec YAML files; an unreadable spec is itself a failed check."""
    from printsim.schema import PrinterSpec

    out: list[ContractCheck] = []
    for path in paths:
        name = Path(path).stem
        try:
            spec = PrinterSpec.from_yaml(path)
        except Exception as exc:  # noqa: BLE001 - reported as a failed check, not a crash
            out.append(ContractCheck("spec_loads", f"specs/{name}", "fail", f"{type(exc).__name__}: {exc}"[:300],
                                     "the YAML parses into a valid PrinterSpec"))
            continue
        try:
            out.extend(check_physics_invariants(spec, name, perturbations=perturbations))
        except Exception as exc:  # noqa: BLE001
            out.append(ContractCheck("model_solves", f"specs/{name}", "fail", f"{type(exc).__name__}: {exc}"[:300],
                                     "the model builds and solves without raising", reference=_DOC))
    return out


def example_spec_paths() -> list[Path]:
    from printsim.presets import find_examples_dir

    return sorted(Path(find_examples_dir()).glob("*.yaml"))

"""Modal strain energy (MSE) damping: closed-form checks and invariants on the real FE system."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import eig, eigh

from printsim.fea.beam3d import assemble_global_system, local_beam_stiffness
from printsim.fea.modal_damping import (
    LOSS_FACTOR_TABLE,
    ElementClasses,
    belt_damping_breakdown,
    classify_elements,
    element_strain_energies,
    loss_factor_audit,
    modal_damping_ratios,
    series_energy_shares,
    strain_energy_damping,
    structural_damping_from_parts,
)
from printsim.geometry import build_assembly
from printsim.schema import PrinterSpec

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _chain_system(k: list[float]) -> SimpleNamespace:
    """Grounded spring chain: node 0 fixed, spring i joins node i to node i+1 (1 DOF per node)."""
    n = len(k) + 1
    big_k = np.zeros((n, n))
    blocks = []
    for i, ki in enumerate(k):
        ke = ki * np.array([[1.0, -1.0], [-1.0, 1.0]])
        dofs = [i, i + 1]
        big_k[np.ix_(dofs, dofs)] += ke
        blocks.append((dofs, ke))
    return SimpleNamespace(
        K=big_k,
        free_dofs=list(range(1, n)),
        member_blocks=[],
        shell_blocks=[],
        spring_blocks=blocks,
        superelement_blocks=[],
    )


def _classes(springs: list[tuple[str, float]]) -> ElementClasses:
    return ElementClasses(member=[], shell=[], spring=springs, superelement=[])


def test_series_springs_static_shares_closed_form() -> None:
    k1, k2, eta1, eta2 = 2.0e5, 5.0e4, 0.002, 0.10
    sys_ = _chain_system([k1, k2])
    u = np.linalg.solve(sys_.K[np.ix_(sys_.free_dofs, sys_.free_dofs)], np.array([0.0, 1.0]))
    out = strain_energy_damping(sys_, _classes([("metal", eta1), ("rubber", eta2)]), (u,))
    s1 = (1.0 / k1) / (1.0 / k1 + 1.0 / k2)
    assert out.energy_share["metal"] == pytest.approx(s1, rel=1e-12)
    assert out.energy_share["rubber"] == pytest.approx(1.0 - s1, rel=1e-12)
    assert out.loss_factor == pytest.approx(s1 * eta1 + (1.0 - s1) * eta2, rel=1e-12)
    assert out.damping_ratio == pytest.approx(0.5 * out.loss_factor, rel=1e-12)
    assert series_energy_shares({"a": 1.0 / k1, "b": 1.0 / k2})["a"] == pytest.approx(s1, rel=1e-12)


def test_two_material_axial_bar_closed_form() -> None:
    """Steel + aluminium bar in tension (real 12-DOF beam elements): U_i is proportional to L_i/(E_i A)."""
    area, length = 1.0e-4, 0.2
    e_vals = (210e9, 69e9)
    big_k = np.zeros((18, 18))
    blocks = []
    for i, e_pa in enumerate(e_vals):
        k_loc = local_beam_stiffness(
            e_pa=e_pa, g_pa=e_pa / 2.6, area=area, iy=1e-9, iz=1e-9, j_torsion=2e-9, length=length
        )
        dofs = list(range(6 * i, 6 * i + 12))
        big_k[np.ix_(dofs, dofs)] += k_loc
        blocks.append((dofs, k_loc, np.zeros((12, 12)), length))
    sys_ = SimpleNamespace(
        K=big_k,
        free_dofs=list(range(6, 18)),
        member_blocks=blocks,
        shell_blocks=[],
        spring_blocks=[],
        superelement_blocks=[],
    )
    f = np.zeros(12)
    f[6] = 1.0  # axial unit force at the free end (global dof 12)
    u = np.linalg.solve(big_k[6:, 6:], f)
    eta_st, eta_al = 0.0004, 0.002
    cls = ElementClasses(member=[("steel", eta_st), ("aluminium", eta_al)], shell=[], spring=[], superelement=[])
    out = strain_energy_damping(sys_, cls, (u,))
    c = np.array([length / (e * area) for e in e_vals])
    share = c / c.sum()
    assert out.energy_share["steel"] == pytest.approx(share[0], rel=1e-9)
    assert out.loss_factor == pytest.approx(share[0] * eta_st + share[1] * eta_al, rel=1e-9)


def test_mse_matches_complex_eigenvalues_of_hysteretic_chain() -> None:
    """Ground truth: K* = sum k_i (1 + i eta_i); Im(lambda*)/Re(lambda*) of each mode is its loss factor.

    MSE is its first-order perturbation, so the two agree to O(eta^2).
    """
    k = [3.0e5, 1.2e5, 8.0e4]
    etas = [0.001, 0.08, 0.02]
    masses = np.diag([0.4, 0.25, 0.6])
    sys_ = _chain_system(k)
    kff = sys_.K[1:, 1:]
    _lam, phi = eigh(kff, masses)
    out = modal_damping_ratios(sys_, _classes([(f"s{i}", e) for i, e in enumerate(etas)]), phi)

    k_star = np.zeros((4, 4), dtype=complex)
    for i, (ki, ei) in enumerate(zip(k, etas)):
        k_star[np.ix_([i, i + 1], [i, i + 1])] += ki * (1.0 + 1j * ei) * np.array([[1, -1], [-1, 1]])
    lam_star = np.sort_complex(eig(k_star[1:, 1:], masses, right=False))
    for j, mode in enumerate(out):
        eta_exact = lam_star[j].imag / lam_star[j].real
        assert mode.loss_factor == pytest.approx(eta_exact, abs=5e-4)
        assert sum(mode.energy_share.values()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("preset", ["corexy_voron_style", "vzbot_330_awd", "cartesian_bedslinger"])
def test_energy_shares_sum_to_one_on_real_assembly(preset: str) -> None:
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / f"{preset}.yaml"))
    system = assemble_global_system(asm)
    th = system.node_idx[asm.toolhead_node_id]
    loads = []
    for d in (0, 1):
        f = np.zeros(system.K.shape[0])
        f[6 * th + d] = 1.0
        loads.append(f)
    out = structural_damping_from_parts(asm, system, loads, exclude=())
    assert sum(out.energy_share.values()) == pytest.approx(1.0, abs=1e-12)
    # Element energies of the same shapes add up to 1/2 u^T K u
    lu = system.reduced_stiffness_lu()
    total = 0.0
    for f in loads:
        u_full = np.zeros(system.K.shape[0])
        u_full[system.free_dofs] = lu.solve(f[system.free_dofs])
        total += 0.5 * float(u_full @ system.K @ u_full)
        assert sum(float(e.sum()) for e in element_strain_energies(system, u_full)) == pytest.approx(
            0.5 * float(u_full @ system.K @ u_full), rel=1e-10
        )
    assert out.total_energy_j == pytest.approx(total, rel=1e-10)
    assert 0.0 < out.damping_ratio < 0.25


def test_uniform_loss_factor_gives_same_damping_for_every_mode() -> None:
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml"))
    system = assemble_global_system(asm)
    real = classify_elements(asm, system)
    eta = 0.037
    uniform = ElementClasses(
        member=[(k, eta) for k, *_ in real.member],
        shell=[(k, eta) for k, *_ in real.shell],
        spring=[(k, eta) for k, *_ in real.spring],
        superelement=[(k, eta) for k, *_ in real.superelement],
    )
    _lam, phi = eigh(system.reduced_stiffness(), system.reduced_mass(), subset_by_index=[0, 7])
    for mode in modal_damping_ratios(system, uniform, phi):
        assert mode.loss_factor == pytest.approx(eta, rel=1e-9)
        assert mode.damping_ratio == pytest.approx(0.5 * eta, rel=1e-9)


def test_belt_breakdown_series_shares() -> None:
    from printsim.fea.components import operating_belt
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml"))
    det = compute_drive_stiffness_details_n_per_m(asm, "X")
    belt = operating_belt(asm.spec)
    out = belt_damping_breakdown(belt, det)
    assert sum(out.energy_share.values()) == pytest.approx(1.0, abs=1e-12)
    c = {
        "cord": 1.0 / det["k_belt_cord_n_m"],
        "tooth": 1.0 / det["k_tooth_mesh_n_m"],
        "idler": 1.0 / det["k_idler_shaft_n_m"],
    }
    cord_key = f"belt_cord_{belt.core}"
    assert out.energy_share[cord_key] == pytest.approx(c["cord"] / sum(c.values()), rel=1e-12)


def test_fiberglass_cord_loss_factor_is_proportional_to_frequency(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kelvin-Voigt cord: eta(f) = 2 pi f c_A / EA is linear through the origin and equals its
    reference value at 100 Hz (Cepon, Manin & Boltezar 2011: 0.085, next to the old assumed constant 0.088)."""
    import printsim.fea.modal_damping as md

    lf = LOSS_FACTOR_TABLE["belt_cord_fiberglass"]
    assert lf.f_ref_hz == 100.0
    # Poly-V per-rib values: EA 30,400 N, c_A 4.1 N s
    assert lf.eta_f_ref == pytest.approx(2.0 * np.pi * 100.0 * 4.1 / 30_400.0, abs=5e-4)
    monkeypatch.setattr(md, "FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS", True)
    freqs = np.array([20.0, 40.0, 100.0, 150.0, 300.0])
    etas = np.array([md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, f) for f in freqs])
    assert etas / freqs == pytest.approx(np.full(freqs.size, lf.eta_f_ref / 100.0), rel=1e-12)
    assert md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 100.0) == pytest.approx(lf.eta_f_ref, rel=1e-12)
    # Within 0.003 of the assumed constant 0.088 it was tested against at 100 Hz. That constant is now the
    # calibrated 0.123 (2026-11-30); the option, when on, replaces it and has not been re-tested against it.
    assert abs(lf.eta_f_ref - 0.088) < 0.005
    assert lf.eta_f_ref < lf.eta
    # No frequency, or entries without a Kelvin-Voigt value: the constant table
    assert md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, None) == lf.eta
    assert md.belt_cord_loss_factor("belt_cord_aramid", 25.0, 40.0) == LOSS_FACTOR_TABLE["belt_cord_aramid"].eta


def test_frequency_proportional_belt_loss_off_is_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the switch off, passing the drive-mode frequency changes nothing; on, the cord term scales."""
    import printsim.fea.modal_damping as md
    from printsim.fea.components import operating_belt
    from printsim.kinematics.solvers import compute_drive_stiffness_details_n_per_m

    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml"))
    det = compute_drive_stiffness_details_n_per_m(asm, "X")
    belt = operating_belt(asm.spec)
    assert belt.core == "fiberglass"
    monkeypatch.setattr(md, "FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS", False)
    monkeypatch.setattr(md, "TAUT_KELVIN_VOIGT_BELT_LOSS", False)
    ref = belt_damping_breakdown(belt, det)
    for f in (40.0, 100.0, 150.0):
        assert belt_damping_breakdown(belt, det, freq_hz=f).loss_factor == ref.loss_factor
    monkeypatch.setattr(md, "FREQUENCY_PROPORTIONAL_BELT_CORD_LOSS", True)
    lo = belt_damping_breakdown(belt, det, freq_hz=40.0)
    hi = belt_damping_breakdown(belt, det, freq_hz=150.0)
    assert lo.loss_factor < ref.loss_factor < hi.loss_factor
    assert hi.component_loss_factor["belt_cord_fiberglass"] == pytest.approx(
        1.5 * LOSS_FACTOR_TABLE["belt_cord_fiberglass"].eta_f_ref, rel=1e-12
    )


def test_every_table_entry_has_a_basis_and_source() -> None:
    assert LOSS_FACTOR_TABLE, "loss factor table is empty"
    for row in loss_factor_audit():
        assert row["basis"] in ("cited", "extrapolated", "calibrated", "assumed")
        assert row["source"]
        assert 0.0 <= row["loss_factor"] < 2.0
        if row["basis"] == "calibrated":
            assert row["source"].startswith("CALIBRATED"), row["component"]


def test_joints_and_belt_cords_carry_the_calibrated_loss_factors() -> None:
    """Bolted joints, panel fasteners and every belt cord are fitted to measured printers (2026-11-30)."""
    from printsim.fea.modal_damping import is_assumed, is_calibrated

    for key in ("bolted_joint", "panel_fastener", "belt_cord_fiberglass", "belt_cord_aramid",
                "belt_cord_steel", "belt_elastomer_tpu"):
        assert is_calibrated(key) and not is_assumed(key), key
    assert LOSS_FACTOR_TABLE["bolted_joint"].eta == pytest.approx(0.30)
    assert LOSS_FACTOR_TABLE["panel_fastener"].eta == pytest.approx(0.30)
    # one factor on all cords: x1.4 of the previous assumed values 0.088 / 0.104 / 0.072
    for key, old in (("belt_cord_fiberglass", 0.088), ("belt_cord_aramid", 0.104), ("belt_cord_steel", 0.072)):
        assert LOSS_FACTOR_TABLE[key].eta / old == pytest.approx(1.4, rel=0.01), key
    # the cited EPDM elastomer is not part of the fit
    assert LOSS_FACTOR_TABLE["belt_elastomer_epdm"].basis == "cited"


def test_per_load_structural_damping_recombines_to_the_combined_value() -> None:
    """The combined MSE loss factor is the energy-weighted mean of the per-load ones, exactly."""
    from printsim.fea.modal_damping import structural_damping_by_load

    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    asm = build_assembly(spec)
    system = assemble_global_system(asm)
    n = system.K.shape[0]
    loads = []
    for d in (0, 1):  # unit X and Y forces on every node
        f = np.zeros(n)
        f[d::6] = 1.0
        loads.append(f)
    combined, per_load = structural_damping_by_load(asm, system, loads)
    assert len(per_load) == 2
    weights = [b.total_energy_j for b in per_load]
    recombined = sum(w * b.loss_factor for w, b in zip(weights, per_load)) / sum(weights)
    assert combined.loss_factor == pytest.approx(recombined, rel=1e-9)
    assert combined.total_energy_j == pytest.approx(sum(weights), rel=1e-9)
    assert structural_damping_from_parts(asm, system, loads).loss_factor == pytest.approx(combined.loss_factor)
    for b in (combined, *per_load):
        assert 0.0 < b.calibrated_share < 1.0  # bolted joints / panel fasteners carry part of the energy


def test_cited_fallbacks_match_printdb_record() -> None:
    """Code fallbacks equal the PrintDB record (single source of truth) when PrintDB is installed."""
    from printsim.fea.modal_damping import _PRINTDB_REF
    from printsim.schema.printdb_bridge import get_record_specs, is_printdb_available

    if not is_printdb_available():
        pytest.skip("PrintDB not installed")
    specs = get_record_specs(_PRINTDB_REF)
    if not specs:
        pytest.skip("PrintDB checkout predates the component loss factor record")
    for key, lf in LOSS_FACTOR_TABLE.items():
        if lf.basis != "cited" or key in ("rigid_tie", "hotend_metal", "idler_shaft_steel"):
            continue
        assert specs[f"{key}_loss_factor_ratio"] == pytest.approx(lf.eta), key
        if lf.eta_hot is not None:
            assert specs[f"{key}_hot_loss_factor_ratio"] == pytest.approx(lf.eta_hot), key


def test_coulomb_friction_damping_matches_time_integration() -> None:
    """Forced SDOF with viscous damping and dry friction at resonance: steady amplitude agrees with
    zeta = zeta0 / (1 - beta), beta = 4 F / (pi m a1) (energy balance of the describing function)."""
    import math

    from printsim.fea.modal_damping import coulomb_friction_damping_ratio

    m, f_n, zeta0, f_fric = 0.6, 50.0, 0.03, 0.5
    accel_per_hz = 75.0
    a1 = (4.0 / math.pi) * accel_per_hz * 1e-3 * f_n
    w = 2.0 * math.pi * f_n
    k, c = m * w * w, 2.0 * zeta0 * m * w
    zeta_f = coulomb_friction_damping_ratio(f_fric, m, f_n, zeta0, accel_per_hz_mm_s2=accel_per_hz)
    x_pred = a1 / (2.0 * (zeta0 + zeta_f) * w * w)

    dt = 1.0 / (f_n * 400.0)
    x = v = 0.0
    eps_v = 1e-4  # smoothed sign for the friction force
    amps = []
    for i in range(400 * 220):
        t = i * dt

        def acc(xx: float, vv: float, tt: float) -> float:
            return (m * a1 * math.sin(w * tt) - c * vv - k * xx - f_fric * math.tanh(vv / eps_v)) / m

        k1v, k1x = acc(x, v, t), v
        k2v, k2x = acc(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v, t + 0.5 * dt), v + 0.5 * dt * k1v
        k3v, k3x = acc(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v, t + 0.5 * dt), v + 0.5 * dt * k2v
        k4v, k4x = acc(x + dt * k3x, v + dt * k3v, t + dt), v + dt * k3v
        x += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
        v += dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6.0
        if i > 400 * 180:
            amps.append(abs(x))
    assert max(amps) == pytest.approx(x_pred, rel=0.05)
    # Friction adds damping; a fast bias sweep removes it; no friction gives none
    assert zeta_f > 0.0
    assert coulomb_friction_damping_ratio(0.0, m, f_n, zeta0) == 0.0
    assert coulomb_friction_damping_ratio(f_fric, m, f_n, zeta0, sweep_peak_velocity_mm_s=1e6) < 1e-3 * zeta_f


def test_guideway_friction_uses_cited_seal_resistance() -> None:
    from printsim.fea.modal_damping import (
        GUIDEWAY_FRICTION_COEFFICIENT,
        guideway_block_friction_n,
    )

    f, cited = guideway_block_friction_n("mgn12_rail", "ZF", "H", 0.0)
    assert cited
    assert f >= 0.4  # THK RSR12 maximum seal resistance
    f_load, _ = guideway_block_friction_n("mgn12_rail", "ZF", "H", 100.0)
    assert f_load - f == pytest.approx(GUIDEWAY_FRICTION_COEFFICIENT * 100.0, rel=1e-9)


@pytest.mark.parametrize(
    ("freq_hz", "measured"),
    [(124.7, 14.9e-4), (343.8, 5.95e-4), (673.5, 3.10e-4)],
)
def test_zener_loss_matches_nasa_tm104626(freq_hz: float, measured: float) -> None:
    """6061-T6 strip 1.592 mm thick, NASA TM-104626 Table 3.4, with PrintSim's catalog constants."""
    from printsim.fea.modal_damping import zener_loss_factor
    from printsim.schema.materials import MATERIAL_CATALOG

    m = MATERIAL_CATALOG["aluminum_6061_t6"]
    eta = zener_loss_factor(
        freq_hz,
        1.592e-3,
        youngs_modulus_pa=m.youngs_modulus_pa,
        thermal_expansion_1_k=m.thermal_expansion_1_k,
        density_kg_m3=m.density_kg_m3,
        specific_heat_j_kgk=m.specific_heat_j_kgk,
        thermal_conductivity_w_mk=m.thermal_conductivity_w_mk,
    )
    assert eta == pytest.approx(measured, rel=0.06)


def test_aluminium_sheet_uses_catalog_alloy_not_effective_material() -> None:
    """An effective material (massless-link density) must not change the thermoelastic loss."""
    from printsim.fea.modal_damping import aluminium_sheet_loss_factor
    from printsim.schema.materials import MATERIAL_CATALOG

    real = MATERIAL_CATALOG["aluminum_5052_sheet"]
    fake = real.model_copy(update={"density_kg_m3": 0.001})
    a = aluminium_sheet_loss_factor(real, 3e-3, 50.0, 23.0)
    b = aluminium_sheet_loss_factor(fake, 3e-3, 50.0, 23.0)
    assert a == pytest.approx(b, rel=1e-12)
    assert 1e-4 < a < 2e-3  # thin sheet near its Zener peak sits well above the 1e-4 handbook value
    # Thick section far above its Zener peak keeps the handbook floor
    assert aluminium_sheet_loss_factor(real, 20e-3, 50.0, 23.0) == pytest.approx(1e-4)


def test_damping_range_brackets_nominal_and_extrapolated_share() -> None:
    asm = build_assembly(PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml"))
    system = assemble_global_system(asm)
    th = system.node_idx[asm.toolhead_node_id]
    loads = []
    for d in (0, 1):
        f = np.zeros(system.K.shape[0])
        f[6 * th + d] = 1.0
        loads.append(f)
    out = structural_damping_from_parts(asm, system, loads)
    assert out.damping_ratio_low <= out.damping_ratio <= out.damping_ratio_high
    assert out.damping_ratio_low < out.damping_ratio  # ABS has a 5x lower second source
    assert 0.0 < out.extrapolated_share < 1.0  # rail carriage contacts (size-25 guide data)


def test_coulomb_half_power_damping_ratio_exact_closed_form_and_frf() -> None:
    """Exact Den Hartog harmonic-balance -3 dB half-power width matches full FRF solve & closed form."""
    import math

    from printsim.fea.modal_damping import (
        coulomb_friction_damping_ratio,
        coulomb_half_power_damping_ratio,
    )

    m, f_n, z0, accel_per_hz = 0.6, 50.0, 0.03, 75.0
    a1 = (4.0 / math.pi) * accel_per_hz * 1e-3 * f_n
    r_grid = np.linspace(0.05, 2.5, 40_000)

    # Default width_mode="peak" stays bit-identical to explicit width_mode="peak"
    f_sample = 0.5
    assert coulomb_friction_damping_ratio(f_sample, m, f_n, z0, accel_per_hz) == (
        coulomb_friction_damping_ratio(f_sample, m, f_n, z0, accel_per_hz, width_mode="peak")
    )
    with pytest.raises(ValueError, match="Unknown width_mode"):
        coulomb_friction_damping_ratio(f_sample, m, f_n, z0, accel_per_hz, width_mode="invalid")

    # Verify across beta values against both closed form and exact numerical FRF solution
    expected_ratios = (
        (0.10, 0.9568),
        (0.25, 0.8844),
        (0.40, 0.8007),
        (0.50, 0.7368),
        (0.60, 0.6642),
    )
    prev_zf_hp = 0.0
    for beta, exp_ratio in expected_ratios:
        f_fric = beta * (math.pi * m * a1) / 4.0
        zf_pk = coulomb_friction_damping_ratio(f_fric, m, f_n, z0, accel_per_hz, width_mode="peak")
        zf_hp = coulomb_friction_damping_ratio(f_fric, m, f_n, z0, accel_per_hz, width_mode="half_power")
        assert zf_hp == coulomb_half_power_damping_ratio(f_fric, m, f_n, z0, accel_per_hz)

        z_tot_pk = z0 + zf_pk
        z_tot_hp = z0 + zf_hp
        # Exact closed-form ratio: sqrt(2 - (1 + (sqrt(2) - 1) * beta)^2)
        closed_ratio = math.sqrt(2.0 - (1.0 + (math.sqrt(2.0) - 1.0) * beta) ** 2)
        assert z_tot_hp / z_tot_pk == pytest.approx(closed_ratio, rel=1e-12)
        assert z_tot_hp / z_tot_pk == pytest.approx(exp_ratio, abs=1e-3)
        assert 0.0 < zf_hp < zf_pk
        assert zf_hp > prev_zf_hp
        prev_zf_hp = zf_hp

        # Exact numerical FRF verification from [(1-r^2)^2 + (2 z0 r)^2] u^2 + 2(2 z0 r) beta u + beta^2 = 1
        d = (1.0 - r_grid * r_grid) ** 2
        v = 2.0 * z0 * r_grid
        u = (np.sqrt(v * v + d * (1.0 - beta * beta)) - v * beta) / (d + v * v)
        # Mobility FRF v_mob = r * u has exact peak at r=1 and exact half-power width = z_tot_hp
        mob = r_grid * u
        pk_i = int(np.argmax(mob))
        mob_hp = float(mob[pk_i]) / math.sqrt(2.0)
        lo_i = int(np.where((r_grid < r_grid[pk_i]) & (mob <= mob_hp))[0][-1])
        hi_i = int(np.where((r_grid > r_grid[pk_i]) & (mob <= mob_hp))[0][0])
        z_mob_num = float(r_grid[hi_i] - r_grid[lo_i]) / (2.0 * float(r_grid[pk_i]))
        assert z_tot_hp == pytest.approx(z_mob_num, rel=3e-3)

        # Displacement FRF u(r) agrees to O(z0^2) (< 1.5% at z0=0.03)
        pk_u = int(np.argmax(u))
        u_hp = float(u[pk_u]) / math.sqrt(2.0)
        lo_u = int(np.where((r_grid < r_grid[pk_u]) & (u <= u_hp))[0][-1])
        hi_u = int(np.where((r_grid > r_grid[pk_u]) & (u <= u_hp))[0][0])
        z_disp_num = float(r_grid[hi_u] - r_grid[lo_u]) / (2.0 * float(r_grid[pk_u]))
        assert z_tot_hp == pytest.approx(z_disp_num, rel=0.015)

    # Smooth beta -> 0 limit: zf_hp / (z0 * beta) -> 2 - sqrt(2) and zero friction -> 0.0
    assert coulomb_half_power_damping_ratio(0.0, m, f_n, z0, accel_per_hz) == 0.0
    beta_tiny = 1e-6
    f_tiny = beta_tiny * (math.pi * m * a1) / 4.0
    zf_tiny = coulomb_half_power_damping_ratio(f_tiny, m, f_n, z0, accel_per_hz)
    assert zf_tiny / (z0 * beta_tiny) == pytest.approx(2.0 - math.sqrt(2.0), rel=1e-5)

    # Fast bias sweep suppresses Coulomb damping in half_power mode as well
    zf_hp_0 = coulomb_half_power_damping_ratio(0.5, m, f_n, z0, accel_per_hz)
    zf_hp_fast = coulomb_half_power_damping_ratio(
        0.5, m, f_n, z0, accel_per_hz, sweep_peak_velocity_mm_s=1e6
    )
    assert zf_hp_fast < 1e-3 * zf_hp_0


def test_bracket_assembly_damping_ratio_series_blend_and_clamping() -> None:
    """bracket_assembly_damping_ratio blends bulk material and bolted_joint by compliance share."""
    from printsim.fea.modal_damping import (
        bracket_assembly_damping_ratio,
        bracket_damping_ratio,
        component_loss_factor,
    )
    from printsim.schema import get_material

    eta_joint = component_loss_factor("bolted_joint", 25.0)
    for mat_id in ("aluminum_6061_t6", "abs_printed", "pa12_cf_printed"):
        mat = get_material(mat_id)
        z_bulk = bracket_damping_ratio(mat, 25.0)
        assert bracket_assembly_damping_ratio(mat, 25.0, 0.0) == pytest.approx(z_bulk, rel=1e-12)
        assert bracket_assembly_damping_ratio(mat, 25.0, -0.5) == pytest.approx(z_bulk, rel=1e-12)
        assert bracket_assembly_damping_ratio(mat, 25.0, 1.0) == pytest.approx(0.5 * eta_joint, rel=1e-12)
        assert bracket_assembly_damping_ratio(mat, 25.0, 2.0) == pytest.approx(0.5 * eta_joint, rel=1e-12)
        z_25 = bracket_assembly_damping_ratio(mat, 25.0, 0.25)
        z_50 = bracket_assembly_damping_ratio(mat, 25.0, 0.50)
        assert z_25 == pytest.approx(0.75 * z_bulk + 0.25 * 0.5 * eta_joint, rel=1e-12)
        assert z_50 == pytest.approx(0.50 * z_bulk + 0.50 * 0.5 * eta_joint, rel=1e-12)
        assert z_bulk < z_25 < z_50 < 0.5 * eta_joint


def test_panel_bolted_flush_vs_clip_enclosure_classification() -> None:
    """clip_enclosure keeps EPDM foam tape (0.30); flush bolted_structural uses panel_bolted_flush (0.13)."""
    assert LOSS_FACTOR_TABLE["panel_bolted_flush"].eta == pytest.approx(0.13)
    assert LOSS_FACTOR_TABLE["panel_bolted_flush"].eta < 0.22  # strictly below silicone_gasket
    assert LOSS_FACTOR_TABLE["panel_fastener"].eta == pytest.approx(0.30)

    spec_clip = PrinterSpec.model_validate(
        {
            "name": "Clip Enclosure",
            "architecture": "corexy",
            "frame": {
                "enclosed_panels": True,
                "panel_mounting": "clip_enclosure",
                "panel_material": "acrylic_pmma",
                "panel_thickness_mm": 3.0,
            },
        }
    )
    spec_bolted = PrinterSpec.model_validate(
        {
            "name": "Bolted Structural",
            "architecture": "corexy",
            "frame": {
                "enclosed_panels": True,
                "panel_mounting": "bolted_structural",
                "panel_material": "aluminum_5052_sheet",
                "panel_thickness_mm": 3.0,
            },
        }
    )
    asm_c = build_assembly(spec_clip)
    cls_c = classify_elements(asm_c, assemble_global_system(asm_c))
    panel_c = [e for sp, e in zip(asm_c.fastener_springs, cls_c.spring) if sp.bay in ("rear", "left", "right")]
    assert panel_c and all(k == "panel_fastener" and eta == pytest.approx(0.30) for k, eta, *_ in panel_c)

    asm_b = build_assembly(spec_bolted)
    cls_b = classify_elements(asm_b, assemble_global_system(asm_b))
    panel_b = [e for sp, e in zip(asm_b.fastener_springs, cls_b.spring) if sp.bay in ("rear", "left", "right")]
    assert panel_b and all(k == "panel_bolted_flush" and eta == pytest.approx(0.13) for k, eta, *_ in panel_b)

    # Mixed per-face mounting: bolted left/right sides get panel_bolted_flush, clipped rear keeps panel_fastener
    spec_mixed = PrinterSpec.model_validate(
        {
            "name": "Mixed Panel Mounting",
            "architecture": "corexy",
            "frame": {
                "enclosed_panels": True,
                "panel_mounting": "clip_enclosure",
                "panel_material": "g10_fr4",
                "panel_thickness_mm": 4.0,
                "panel_overrides": {
                    "left": {"material": "aluminum_5052_sheet", "thickness_mm": 3.175, "mounting": "bolted_structural"},
                    "right": {"material": "aluminum_5052_sheet", "thickness_mm": 3.175, "mounting": "bolted_structural"},
                },
            },
        }
    )
    asm_m = build_assembly(spec_mixed)
    cls_m = classify_elements(asm_m, assemble_global_system(asm_m))
    side_m = [e for sp, e in zip(asm_m.fastener_springs, cls_m.spring) if sp.bay in ("left", "right")]
    rear_m = [e for sp, e in zip(asm_m.fastener_springs, cls_m.spring) if sp.bay == "rear"]
    assert side_m and all(k == "panel_bolted_flush" and eta == pytest.approx(0.13) for k, eta, *_ in side_m)
    assert rear_m and all(k == "panel_fastener" and eta == pytest.approx(0.30) for k, eta, *_ in rear_m)


def test_receptance_secondary_mode_residue_conservation_and_damping_attenuation() -> None:
    """Splitting a secondary residue across N panel-hybridized modes conserves sum(amp^2) and attenuates high-loss modes as 1/zeta."""
    from printsim.fea.modal import _receptance_structural_freq_and_psd
    import math

    # Primary structural mode at 100 Hz (r=1.0, zeta=0.04) + secondary mode at 165 Hz (r=0.40, zeta=0.04)
    _, sec_single = _receptance_structural_freq_and_psd(
        [(100.0, 1.0), (165.0, 0.40)],
        fallback_hz=100.0,
        damping_ratio=0.04,
        cand_indices=[0, 1],
        mode_damping_fn=lambda i: 0.04,
    )
    assert len(sec_single) == 1
    amp_single = sec_single[0][1]

    # Split the exact same secondary residue 0.40 across N=4 closely hybridized panel modes
    n_split = 4
    rmodes_split = [(100.0, 1.0)] + [(165.0, 0.40 / n_split)] * n_split
    _, sec_split = _receptance_structural_freq_and_psd(
        rmodes_split,
        fallback_hz=100.0,
        damping_ratio=0.04,
        cand_indices=list(range(1 + n_split)),
        mode_damping_fn=lambda i: 0.04,
    )
    assert len(sec_split) == n_split
    # Parseval energy conservation: sum(amp_k^2) == amp_single^2 (no N-fold inflation)
    energy_split = sum(m[1] ** 2 for m in sec_split)
    assert energy_split == pytest.approx(amp_single**2, rel=1e-6)
    for m in sec_split:
        assert m[1] == pytest.approx(amp_single / math.sqrt(n_split), rel=1e-6)

    # High-damping attenuation: mode_zeta = 0.12 (3x zeta_ref=0.04) attenuates amplitude by exact zeta_ref / mode_zeta = 1/3
    _, sec_damped = _receptance_structural_freq_and_psd(
        [(100.0, 1.0), (165.0, 0.40)],
        fallback_hz=100.0,
        damping_ratio=0.04,
        cand_indices=[0, 1],
        mode_damping_fn=lambda i: 0.04 if i == 0 else 0.12,
    )
    assert len(sec_damped) == 1
    assert sec_damped[0][1] == pytest.approx(amp_single * (0.04 / 0.12), rel=1e-6)

    # Lightly damped secondary (mode_zeta < zeta_ref) is not inflated above unity
    _, sec_light = _receptance_structural_freq_and_psd(
        [(100.0, 1.0), (165.0, 0.40)],
        fallback_hz=100.0,
        damping_ratio=0.04,
        cand_indices=[0, 1],
        mode_damping_fn=lambda i: 0.04 if i == 0 else 0.02,
    )
    assert len(sec_light) == 1
    assert sec_light[0][1] == pytest.approx(amp_single, rel=1e-6)


def test_taut_kelvin_voigt_belt_viscoelasticity_monotonic_and_costello_blend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Combined Costello crimp + taut Kelvin-Voigt rate loss increases linearly with f at fixed T,
    decreases monotonically with T at fixed f, and respects TAUT_KELVIN_VOIGT_BELT_LOSS."""
    import printsim.fea.modal_damping as md
    from printsim.fea.belt_micromechanics import cord_crimp_energy_fraction

    lf = LOSS_FACTOR_TABLE["belt_cord_fiberglass"]
    assert lf.eta_kv_taut is not None and lf.eta_kv_taut > 0.0
    t_hi = 60.0
    f_crimp_hi = cord_crimp_energy_fraction(t_hi, profile_family="2gt", width_mm=9.0, core="fiberglass")

    # Closed-form check at fixed tension across frequencies
    eta_0 = md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, None, tension_n=t_hi, width_mm=9.0)
    eta_50 = md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 50.0, tension_n=t_hi, width_mm=9.0)
    eta_100 = md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 100.0, tension_n=t_hi, width_mm=9.0)
    eta_150 = md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 150.0, tension_n=t_hi, width_mm=9.0)
    assert eta_0 < eta_50 < eta_100 < eta_150
    expected_delta_100 = lf.eta_kv_taut * (1.0 - f_crimp_hi)
    assert (eta_100 - eta_0) == pytest.approx(expected_delta_100, rel=1e-9)
    assert (eta_150 - eta_0) == pytest.approx(1.5 * expected_delta_100, rel=1e-9)

    # Low tension still stays more damped than high tension at a typical 65 Hz Y mode
    eta_lo_t = md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 65.0, tension_n=8.0, width_mm=6.0)
    eta_hi_t = md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 65.0, tension_n=60.0, width_mm=9.0)
    assert eta_lo_t > eta_hi_t

    # Toggle off restores pure Costello tension-only loss
    monkeypatch.setattr(md, "TAUT_KELVIN_VOIGT_BELT_LOSS", False)
    assert md.belt_cord_loss_factor("belt_cord_fiberglass", 25.0, 120.0, tension_n=t_hi, width_mm=9.0) == pytest.approx(
        eta_0, rel=1e-12
    )


def test_viscous_guideway_and_idler_drag_analytical_and_isolation() -> None:
    """Viscous grease drag follows zeta = c_v / (4 pi m f), is amplitude-independent, and zeros
    cleanly on rigid_gantry / rigid_belts / linear_motor axes."""
    import math
    from printsim.fea.modal_damping import (
        GUIDEWAY_VISCOUS_DRAG_N_S_PER_M,
        IDLER_VISCOUS_DRAG_N_S_PER_M,
        axis_viscous_drag_n_s_per_m,
        viscous_drag_damping_ratio,
    )

    # Closed-form SI identity: zeta = c_v / (4 pi m f)
    assert viscous_drag_damping_ratio(0.0, 0.4, 100.0) == 0.0
    assert viscous_drag_damping_ratio(2.0, 0.4, 100.0) == pytest.approx(
        2.0 / (4.0 * math.pi * 0.4 * 100.0), rel=1e-12
    )
    # Inversely proportional to mass and frequency
    assert viscous_drag_damping_ratio(2.0, 0.4, 100.0) == pytest.approx(
        2.0 * viscous_drag_damping_ratio(2.0, 0.8, 100.0), rel=1e-12
    )

    # CoreXY 2WD vs AWD idler count + rigid isolation switches
    spec_2wd = PrinterSpec.from_yaml(EXAMPLES / "voron_trident_300.yaml")
    asm_2wd = build_assembly(spec_2wd)
    c_x_2wd, info_x = axis_viscous_drag_n_s_per_m(asm_2wd, "X")
    c_y_2wd, info_y = axis_viscous_drag_n_s_per_m(asm_2wd, "Y")
    assert info_x["blocks"] == 1 and info_x["idlers"] == 8
    assert info_y["blocks"] == 2 and info_y["idlers"] == 8
    assert c_x_2wd == pytest.approx(GUIDEWAY_VISCOUS_DRAG_N_S_PER_M + 8 * IDLER_VISCOUS_DRAG_N_S_PER_M)
    assert c_y_2wd == pytest.approx(2 * GUIDEWAY_VISCOUS_DRAG_N_S_PER_M + 8 * IDLER_VISCOUS_DRAG_N_S_PER_M)

    # Rigid belts zeroes idler drag; rigid gantry zeroes guideway drag
    c_rb, info_rb = axis_viscous_drag_n_s_per_m(asm_2wd, "X", rigid_belts=True)
    assert info_rb["idlers"] == 0 and c_rb == pytest.approx(GUIDEWAY_VISCOUS_DRAG_N_S_PER_M)
    c_all_rigid, _ = axis_viscous_drag_n_s_per_m(asm_2wd, "X", rigid_gantry=True, rigid_belts=True)
    assert c_all_rigid == 0.0

    # AWD CoreXY has 6 idlers (2 front idlers replaced by driven motors)
    spec_awd = spec_2wd.model_copy(deep=True)
    spec_awd.gantry.drive_mode = "awd"
    c_x_awd, info_awd = axis_viscous_drag_n_s_per_m(build_assembly(spec_awd), "X")
    assert info_awd["idlers"] == 6
    assert c_x_awd < c_x_2wd


def test_modal_psd_friction_uses_den_hartog_half_power_and_water_cooled_conduit() -> None:
    """Modal PSD friction uses exact Den Hartog -3 dB width (narrower than peak-amplitude ratio),
    and water_cooled / legacy cable_chain conduits carry nonzero physical whip damping."""
    from printsim.fea.modal import solve_modal_fea
    from printsim.fea.modal_damping import (
        axis_guideway_friction_n,
        coulomb_friction_damping_ratio,
        coulomb_half_power_damping_ratio,
    )
    from printsim.schema.printer import ToolheadSpec

    spec = PrinterSpec.from_yaml(EXAMPLES / "corexy_voron_style.yaml")
    asm = build_assembly(spec)
    mod = solve_modal_fea(asm)
    assert mod.damping_breakdown is not None
    bd_x = mod.damping_breakdown["x"]["components"]
    f_rail_x, _ = axis_guideway_friction_n(asm, "X")
    z_other = (
        bd_x["frame"] + bd_x["belt"] + bd_x["motor"] + bd_x["bracket"] + bd_x["mount"] + bd_x["viscous_drag"]
    )
    z_pk = coulomb_friction_damping_ratio(f_rail_x, mod.shaper_x.moving_mass_kg, mod.shaper_x.effective_freq_hz, z_other)
    z_hp = coulomb_half_power_damping_ratio(f_rail_x, mod.shaper_x.moving_mass_kg, mod.shaper_x.effective_freq_hz, z_other)
    assert 0.0 < bd_x["friction"] < z_pk
    assert bd_x["friction"] == pytest.approx(z_hp, rel=0.10)

    # water_cooled conduit & legacy cable_chain migration preserve physical whip damping
    th_wc = ToolheadSpec(umbilical_type="water_cooled")
    assert th_wc.effective_umbilical_mass_g == pytest.approx(58.0)
    assert th_wc.effective_umbilical_whip_damping_ratio == pytest.approx(0.009)
    assert th_wc.effective_umbilical_whip_stiffness_n_per_m == pytest.approx(26.0)

    th_cc = ToolheadSpec.model_validate({"umbilical_type": "cable_chain"})
    assert th_cc.umbilical_type == "custom"
    assert th_cc.effective_umbilical_mass_g == pytest.approx(60.0)
    assert th_cc.effective_umbilical_whip_damping_ratio == pytest.approx(0.012)

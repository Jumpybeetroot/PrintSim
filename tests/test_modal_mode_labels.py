"""Mode labels read from the eigen-solution: panel drum and nozzle pitch-twist.

``panel_drum_freq_hz`` and ``nozzle_pitch_twist_freq_hz`` each name one resonance out of the scanned
modes. Both are defined by a physical share (panel energy, toolhead tilt inertia) and both treat
modes closer than one half-power bandwidth as a single resonance, so the label follows the mode
through a crossing instead of landing on whichever eigenvector passes a threshold first.

The first four tests are closed-form: small hand-built systems whose answer is known exactly. The
next two sweep a real printer through the crossing that used to make the label jump.

The last two cover the reported mode list. A Z-dominant mode is dropped from it when its X and Y
nozzle residues are under 5 % of the largest. At a crossing one structural mode's residue is split
between two hybrid eigenvectors; the resonance is counted once, at the hybrid holding most of it.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import eigh

from printsim.fea.modal import (
    _panel_drum_frequency_hz,
    _resonance_pooled_residues,
    _toolhead_tilt_frequency_hz,
    solve_modal_fea,
)
from printsim.geometry.builder import build_assembly
from printsim.schema.printer import HotendSpec, PrinterSpec

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
ZETA = 0.04


def _hz(lam: float) -> float:
    return math.sqrt(lam) / (2.0 * math.pi)


def _modes(k: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """M-orthonormal eigenpairs in ascending order, as ``_solve_generalized_eigenproblem`` returns them."""
    lam, vec = eigh(k, m)
    return lam, vec


def test_tilt_label_is_the_rotational_resonance_of_a_rigid_body_on_springs() -> None:
    """One rigid body on six uncoupled springs: pitch at sqrt(k_rx / I_x), roll at sqrt(k_ry / I_y)."""
    mass, i_x, i_y, i_z = 0.35, 6.0e-4, 3.5e-4, 2.0e-4
    k_rx, k_ry = 420.0, 610.0
    m = np.diag([mass, mass, mass, i_x, i_y, i_z])
    # Translation springs put three modes below both tilt modes; they must not be picked
    k = np.diag([2.0e4, 3.0e4, 5.0e4, k_rx, k_ry, 900.0])
    lam, vec = _modes(k, m)
    label = _toolhead_tilt_frequency_hz(
        lam, vec, m, list(range(6)), 6, [np.zeros(3)], [0], ZETA
    )
    f_pitch, f_roll = _hz(k_rx / i_x), _hz(k_ry / i_y)
    assert _hz(2.0e4 / mass) < f_pitch < f_roll
    assert label == pytest.approx(f_pitch, rel=1e-9)

    # Stiffening the pitch spring past the roll spring hands the label to the roll resonance
    k_stiff = k.copy()
    k_stiff[3, 3] = 4.0 * k_rx
    lam, vec = _modes(k_stiff, m)
    label_stiff = _toolhead_tilt_frequency_hz(
        lam, vec, m, list(range(6)), 6, [np.zeros(3)], [0], ZETA
    )
    assert label_stiff == pytest.approx(f_roll, rel=1e-9)


def test_tilt_label_of_a_pinned_offset_body_follows_the_parallel_axis_theorem() -> None:
    """Carriage node held in translation, mass hanging 40 mm below it: f = sqrt(k / (I_cm + m d^2))."""
    mass, i_cm, drop_m = 0.30, 1.2e-4, 0.040
    k_rx = 500.0
    # Two toolhead nodes joined rigidly are modelled as one 6-DOF reference node at the pivot with
    # the rigid-body mass matrix of a point mass at (0, 0, -drop): m [[I, -[d]x], [[d]x, I_cm - m [d]x[d]x]]
    d = np.array([0.0, 0.0, -drop_m])
    d_x = np.array([[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]])
    m = np.zeros((6, 6))
    m[:3, :3] = mass * np.eye(3)
    m[:3, 3:] = -mass * d_x
    m[3:, :3] = mass * d_x
    m[3:, 3:] = i_cm * np.eye(3) - mass * d_x @ d_x
    k = np.diag([0.0, 0.0, 0.0, k_rx, 3.0 * k_rx, 5.0 * k_rx])
    free = [3, 4, 5]  # translations of the pivot are held
    m_ff, k_ff = m[np.ix_(free, free)], k[np.ix_(free, free)]
    lam, vec = _modes(k_ff, m_ff)
    label = _toolhead_tilt_frequency_hz(lam, vec, m_ff, free, 6, [np.zeros(3)], [0], ZETA)
    assert label == pytest.approx(_hz(k_rx / (i_cm + mass * drop_m**2)), rel=1e-9)


def test_tilt_label_un_mixes_a_tilt_mode_tuned_onto_another_mode() -> None:
    """A tilt mode weakly coupled to a mass tuned to the same frequency splits into two 50/50 hybrids.

    Neither eigenfrequency is the tilt resonance. The projection of the tilt pattern onto the pair
    has Rayleigh quotient k_rx / I_x exactly, which is the answer with the coupling removed.
    """
    i_x, m_other = 5.0e-4, 0.8
    lam_0 = (2.0 * math.pi * 130.0) ** 2
    k_rx, k_other = lam_0 * i_x, lam_0 * m_other
    coupling = 0.01 * math.sqrt(k_rx * k_other)
    # DOF 3 = toolhead rotation about X (node 0), DOF 7 = Y translation of a second body (node 1)
    free = [3, 7]
    m_ff = np.diag([i_x, m_other])
    k_ff = np.array([[k_rx, -coupling], [-coupling, k_other]])
    lam, vec = _modes(k_ff, m_ff)
    assert np.all(np.abs(vec[0] ** 2 * i_x - 0.5) < 1e-6)  # each eigenvector is half tilt
    label = _toolhead_tilt_frequency_hz(
        lam, vec, m_ff, free, 12, [np.zeros(3), np.array([0.1, 0.0, 0.0])], [0], ZETA
    )
    assert label == pytest.approx(130.0, rel=1e-9)
    assert abs(_hz(lam[0]) - 130.0) > 0.5 and abs(_hz(lam[1]) - 130.0) > 0.5


def test_drum_label_un_mixes_a_panel_mode_tuned_onto_a_frame_mode() -> None:
    """A panel mode and a frame mode at the same frequency, weakly coupled, mix 50/50.

    Each eigenvector holds half its energy in the panel, so no single mode is a drum mode. The
    panel-localised combination of the pair has Rayleigh quotient (k_panel + k_c) / m_panel, to
    second order in the frequency split (each mode sits 0.3 Hz off, the label within 0.001 Hz).
    """
    m_panel, m_frame = 0.9, 4.0
    lam_0 = (2.0 * math.pi * 125.0) ** 2
    k_c = 0.01 * lam_0 * m_panel
    k_panel, k_frame = lam_0 * m_panel - k_c, lam_0 * m_frame - k_c
    m_ff = np.diag([m_panel, m_frame])
    k_ff = np.array([[k_panel + k_c, -k_c], [-k_c, k_frame + k_c]])
    lam, vec = _modes(k_ff, m_ff)
    assert np.all(np.abs(vec[0] ** 2 * m_panel - 0.5) < 1e-6)
    shell_blocks = [([0], np.array([[k_panel]]), np.array([[m_panel]]))]
    panel_mask = np.array([True, False])
    label = _panel_drum_frequency_hz(lam, vec, m_ff, [0, 1], 2, panel_mask, shell_blocks, ZETA)
    assert label == pytest.approx(125.0, rel=2e-5)
    assert abs(_hz(lam[0]) - 125.0) > 0.2 and abs(_hz(lam[1]) - 125.0) > 0.2

    # Detuned by 30 % the two modes are resolved and the lower, panel-dominated one is the drum
    k_soft = np.array([[0.49 * k_panel + k_c, -k_c], [-k_c, k_frame + k_c]])
    lam, vec = _modes(k_soft, m_ff)
    soft_blocks = [([0], np.array([[0.49 * k_panel]]), np.array([[m_panel]]))]
    label_soft = _panel_drum_frequency_hz(lam, vec, m_ff, [0, 1], 2, panel_mask, soft_blocks, ZETA)
    assert label_soft == pytest.approx(_hz(lam[0]), rel=1e-9)

    # A frame mode the panel only rides on (no shell strain, 30 % of the kinetic energy) is not a drum
    ride_blocks = [([0], np.array([[0.0]]), np.array([[m_panel]]))]
    m_ride = np.diag([0.3, 0.7])
    lam_ride = np.array([lam_0])
    vec_ride = np.array([[1.0], [1.0]])
    assert _panel_drum_frequency_hz(lam_ride, vec_ride, m_ride, [0, 1], 2, panel_mask, ride_blocks, ZETA) == 0.0


def test_drum_label_stays_on_the_drum_mode_through_the_gantry_mode_crossing() -> None:
    """Monolith AWD, bolted aluminium panels: the drum mode crosses the 126 Hz gantry mode near 5.1 mm.

    Between 5.05 and 5.15 mm the eigenvectors of the 126-130 Hz group are mixtures and no single
    mode is panel-dominated. The label must keep rising in equal steps with thickness (f ~ t).
    """
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")
    thicknesses_mm = [4.8, 4.9, 5.0, 5.05, 5.1, 5.15, 5.2, 5.3, 5.4]
    drums: list[float] = []
    for thk in thicknesses_mm:
        s = base.model_copy(deep=True)
        s.frame.enclosed_panels = True
        s.frame.panel_mounting = "bolted_structural"
        s.frame.panel_material = "aluminum_5052_sheet"
        s.frame.panel_thickness_mm = thk
        drums.append(solve_modal_fea(build_assembly(s, panel_mesh_n=2)).panel_drum_freq_hz)

    slope_hz_per_mm = (drums[-1] - drums[0]) / (thicknesses_mm[-1] - thicknesses_mm[0])
    assert 18.0 < slope_hz_per_mm < 24.0  # 124 Hz at 5 mm -> about 21 Hz per mm
    for (t0, f0), (t1, f1) in zip(zip(thicknesses_mm, drums), zip(thicknesses_mm[1:], drums[1:])):
        assert f1 > f0, f"drum fell from {f0:.2f} Hz at {t0} mm to {f1:.2f} Hz at {t1} mm"
        assert (f1 - f0) / (t1 - t0) == pytest.approx(slope_hz_per_mm, rel=0.10), (
            f"drum left the linear law between {t0} and {t1} mm ({f0:.2f} -> {f1:.2f} Hz)"
        )


def test_pitch_twist_label_falls_steadily_with_hotend_mass_and_rises_with_mount_stiffness() -> None:
    """Monotonic sanity checks on two printers: heavier hotend lowers the mode, stiffer mount raises it."""
    for yaml_name in ("voron_monolith_awd.yaml", "voron_trident_300.yaml"):
        base = PrinterSpec.from_yaml(EXAMPLES_DIR / yaml_name)

        by_mass: list[float] = []
        for mass_g in (30.0, 45.0, 60.0, 75.0, 90.0, 105.0, 120.0):
            s = base.model_copy(deep=True)
            s.toolhead.hotend = HotendSpec(preset_id="e3d_v6_groove", mass_g=mass_g)
            by_mass.append(solve_modal_fea(build_assembly(s)).nozzle_pitch_twist_freq_hz)
        assert all(b < a for a, b in zip(by_mass, by_mass[1:])), f"{yaml_name}: {by_mass}"
        # No jump to a neighbouring mode: every 15 g step moves the label by less than 6 %
        assert all(b > 0.94 * a for a, b in zip(by_mass, by_mass[1:])), f"{yaml_name}: {by_mass}"

        by_mount: list[float] = []
        for material in ("abs_printed", "pa12_cf_printed", "aluminum_6061_t6"):
            s = base.model_copy(deep=True)
            s.toolhead.mount_material = material  # type: ignore[assignment]
            by_mount.append(solve_modal_fea(build_assembly(s)).nozzle_pitch_twist_freq_hz)
        assert all(b > a for a, b in zip(by_mount, by_mount[1:])), f"{yaml_name}: {by_mount}"


def test_shared_resonance_residue_is_counted_once_at_its_main_member() -> None:
    """Two hybrids of one structural mode share its residue as sin^2 and cos^2; the sum is exact."""
    theta = math.radians(40.0)
    residue_g = 7.6e-8
    shape_g = np.array([0.0, 0.53, 0.85, 0.0, 0.40, 0.70])  # gantry/toolhead motion of the structural mode
    shape_other = np.array([0.53, 0.01, 0.0, 0.60, 0.0, 0.0])  # an unrelated X mode in the same band
    motion = np.array(
        [
            math.sin(theta) * shape_g,  # mostly-panel hybrid: moves the gantry with the same shape
            math.cos(theta) * shape_g,
            shape_other,
            shape_g,  # same shape, but 40 % higher in frequency: a different resonance
        ]
    )
    freqs = np.array([125.6, 125.9, 130.0, 176.0])
    own = np.array([math.sin(theta) ** 2 * residue_g, math.cos(theta) ** 2 * residue_g, 1.1e-7, 3.0e-8])
    pooled = _resonance_pooled_residues(freqs, motion, own, ZETA)

    assert pooled[1] == pytest.approx(residue_g, rel=1e-12)  # main member carries the whole resonance
    assert pooled[0] == own[0]  # the other hybrid keeps its own share: reported once, not twice
    assert pooled[2] == own[2] and pooled[3] == own[3]
    # Either share alone is under 5 % of a 1e-6 reference; the resonance (7.6 %) is not
    assert own[0] < 0.05e-6 and own[1] < 0.05e-6 < pooled[1]

    # No hybrid partner, or no moving-part nodes at all: nothing changes
    assert np.array_equal(_resonance_pooled_residues(freqs[2:], motion[2:], own[2:], ZETA), own[2:])
    assert np.array_equal(_resonance_pooled_residues(freqs, np.zeros((4, 0)), own, ZETA), own)


def test_fundamental_does_not_step_when_a_panel_mode_crosses_the_first_structural_mode() -> None:
    """Monolith AWD, bolted aluminium panels: the gantry mode is the first reported mode.

    It is Z-dominant with a Y residue of about 7.6 % of the largest (125.7 Hz with the fused kit
    stations, about 127 Hz with the explicit bolted ones). Panel modes cross it near 3.25 mm and
    5.05 mm, where each hybrid alone falls under the 5 % cut; the reported fundamental used to jump
    to the next mode there (147.8 Hz and 130.0 Hz, 17-22 Hz away). It must stay on the gantry mode,
    within the 0.5 Hz the two hybrids are split by.
    """
    base = PrinterSpec.from_yaml(EXAMPLES_DIR / "voron_monolith_awd.yaml")

    def solve(thk_mm: float):
        s = base.model_copy(deep=True)
        s.frame.enclosed_panels = True
        s.frame.panel_mounting = "bolted_structural"
        s.frame.panel_material = "aluminum_5052_sheet"
        s.frame.panel_thickness_mm = thk_mm
        return solve_modal_fea(build_assembly(s, panel_mesh_n=3))

    crossing = {thk: solve(thk) for thk in (4.95, 5.0, 5.025, 5.05, 5.075, 5.1, 5.15)}
    fundamentals = [mo.fundamental_freq_hz for mo in crossing.values()]
    assert max(fundamentals) - min(fundamentals) < 0.5, fundamentals
    # the gantry mode, not the next mode the fundamental used to jump to (>= 4 Hz above it)
    f_gantry = float(np.median(fundamentals))
    assert 120.0 < f_gantry < 135.0, fundamentals
    assert all(abs(f - f_gantry) < 0.75 for f in fundamentals), fundamentals
    # The gantry mode appears once in the list at the crossing, not as two hybrids
    listed = [m.frequency_hz for m in crossing[5.05].modes]
    assert sum(1 for f in listed if abs(f - f_gantry) < 0.75) == 1, listed
    # What goes into the shaper does not depend on the mode list
    fx = [mo.shaper_x.effective_freq_hz for mo in crossing.values()]
    assert max(fx) - min(fx) < 0.3, fx

    assert solve(3.25).fundamental_freq_hz == pytest.approx(solve(3.0).fundamental_freq_hz, rel=0.01)


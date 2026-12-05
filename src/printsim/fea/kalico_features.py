"""Kalico / closed-loop FOC software features: what exists in the firmware, and how far to trust it.

Single source for the feature constants `fea/modal.py` and `fea/mechatronics.py` share and for the
"built / not built" labels the evaluator, the API catalogs and the Studio show.

Everything here is calibrated against **simulation only**: Kalico's firmware-in-the-loop simulator
(`scripts/sim_awd_corexy.py --machines` and `--damping`), its shaper calibrator
(`klippy/extras/shaper_calibrate.py`) and an ideal-motor check. Nothing is hardware-verified.

What the Kalico work established (2026-11):

* Scored on the kernel sent to the motor, like every other shaper (the stock recommendation, which
  PrintSim keeps), Kalico's calibrator gives, relative to `smooth_mzv` at one frequency:
  `smooth_flatness` 1.32x, `smooth_flatness_zvd` 0.66x, `smooth_flatness_ei` 0.64x. On that score
  the fixed inverse-model kernels reduce ringing and do not raise acceleration.
* Scored on what the toolhead does (Kalico `usable_accel.py`, `fea/kalico_usable_accel.py`), the
  belt-stretch term of `smooth_flatness` is worth acceleration only when the belt frequency is
  known where the toolhead is. On corners (the calibrator rule) on Kalico's default +/-5% bed:
  about 1.5x without a belt-frequency map, 2.0x and 2.4x with a map good to +/-3% or +/-2% on a
  clean 100 Hz axis, which Kalico's whole-chain simulation held (on a +/-12.3% bed: 1.1x, 2.1x at
  +/-5%, 2.9x at +/-3%, of which it held 75-100%). These are corner figures and an upper estimate:
  on fine detail (`sim_awd_corexy.py --paths`: short segments, notches, staircases;
  `fea/kalico_fine_detail.py`) Kalico holds less, about 1.25x without a map, 1.4-1.6x at +/-3% and
  1.9-2.0x at +/-2% on Monolith-class Y, and a second resonance carrying 30% of the nozzle's motion
  (`fea/kalico_second_mode.py`) caps it at about 1.1-1.4x (50%: 1.1x). The expected figure is the
  smaller of the whole-chain and fine-detail ones.
* With an ideal motor, one belt mode at 100 Hz, damping ratio 0.05, 25,000 mm/s^2 and a 300 mm/s
  reversal, the miss at the turnaround / ring left over +/-12.3% belt frequency is: `smooth_mzv`
  30 um / 9-11 um, `smooth_flatness` 15 / 3-10, `smooth_flatness_zvd` 91 / 2-6,
  `smooth_flatness_ei` 96 / 4-8.
* Servo bandwidth moves usable acceleration more than the smoother does. Four-motor Monolith with
  feedforward, usable acceleration at a 100 um corner-error limit: position loop 25 Hz gives
  `smooth_mzv` 21,000 and `smooth_flatness_zvd` 62,500 mm/s^2; 50 Hz gives 42,500 and 42,500;
  100 Hz gives 70,000 and 24,500.
"""

from __future__ import annotations

import math

# Bolt-on belt-counter hardware upgrade constants (first-class PrintSim models)
SMART_IDLER_MAP_RESIDUAL_CAP_PCT: float = 1.5
SMART_IDLER_LARGE_DEFLECTION_SCALE: float = 0.5
LOAD_CELL_TENSIONER_MAP_RESIDUAL_CAP_PCT: float = 2.0
LINEAR_ENCODER_CARTESIAN_FOC_MAP_RESIDUAL_CAP_PCT: float = 1.2
LINEAR_ENCODER_COREXY_MAP_RESIDUAL_CAP_PCT: float = 2.0
TMD_DEN_HARTOG_TUNE_EFFICIENCY: float = 0.70


def tmd_den_hartog_delta_zeta(
    tmd_mass_g: float,
    host_mass_kg: float,
    tune_efficiency: float = TMD_DEN_HARTOG_TUNE_EFFICIENCY,
) -> float:
    """Equivalent modal damping added by a Den Hartog Tuned Mass Damper (TMD).

    Uses the classical optimal absorber mass-ratio damping relation
    ``delta_zeta = 0.5 * sqrt(mu / (2 + mu)) * tune_efficiency`` with ``mu = m_tmd / M_host``.
    Returns 0.0 when ``tmd_mass_g <= 0``.
    """
    m_kg = max(0.0, float(tmd_mass_g)) * 1e-3
    if m_kg <= 0.0 or host_mass_kg <= 0.0:
        return 0.0
    mu = min(0.25, m_kg / max(float(host_mass_kg), 0.05))
    return float(min(0.14, 0.5 * math.sqrt(mu / (2.0 + mu)) * float(tune_efficiency)))

# Rotor recoil cancellation (`pin_rotor_ff`, built in Kalico via `host_table` `ff_table_recoil_gain`
# and zero-extra-SPI in-ISR `tmc4671_sync_config_recoil` for `ff_source: internal`; closed-loop DOB
# rejected on 1,000-line encoders due to idle quantization buzz): a planned-trajectory torque that
# holds the rotor against the belt's reaction, so the commanded path sees less of the motor's
# compliance. It can at best remove the motor's compliance share (about 19% of Y compliance on a
# Monolith-class CoreXY: at most about +11% frequency, +23% acceleration), and any finite multiplier
# stays inside that bound. Half the motor compliance is credited (x2.0; simulation only, not
# hardware-verified).
PIN_ROTOR_MOTOR_STIFFNESS_MULT: float = 2.0

# Toolhead IMU active damping (`toolhead_imu_active_damping`, not built, no printer precedent; it
# needs a 4 kHz loop with under about 0.78 ms end-to-end delay). Modelled as extra damping on the
# drive mode. It does not change the recommended shaper or acceleration (see `fea/modal.py`).
IMU_ACTIVE_DAMPING_DELTA_ZETA: float = 0.07

# Bed-map (LPV) scheduling of the smoother frequency (`lpv_workspace_scheduling`, not built): the
# fraction of the belt-frequency spread left after interpolating a 3x3 map. It removes single-zero
# `smooth_flatness`'s robustness derate (back to its tuned, ZV-class score). On the robust kernels
# it lets the calibrator tune them about a quarter higher, which still leaves them below MZV.
LPV_RESIDUAL_SPREAD_FRACTION: float = 0.15

# Usable acceleration with belt-stretch compensation (`fea/kalico_usable_accel.py`).
#
# Share of the predicted gain the expected figure keeps: expected = anchor x (1 + share x (predicted
# gain - 1)). Kalico's whole-chain simulation (`sim_awd_corexy.py --chain`: a belt whose frequency
# changes along the axis, the mapped smoother, the map-following feedforward and the servo) held
# about 75-100% of the predicted gain on its two test machines with a +/-12.3% bed and the predicted
# gain or a little more with its default +/-5% (README_AWD.md, "Checked against the whole chain"); a
# third machine held only half on its worst axis. 0.85 stays as the conservative share and Kalico
# still calls the calibrator's figure an upper estimate.
WHOLE_CHAIN_GAIN_SHARE: float = 0.85
# FOC with the feedforward built into the MCU (`ff_source: internal`): the servo does not follow the
# sharper motor command of a compensating kernel. In Kalico's simulator those kernels came out at
# 0.7-0.9x of `smooth_mzv` at both 25 and 100 Hz position-loop bandwidth (README_AWD.md, "Belt-stretch
# compensation with a short window"). The midpoint is applied as a penalty, not a gain.
FOC_INTERNAL_FF_GAIN: float = 0.8
FOC_INTERNAL_FF_GAIN_RANGE: tuple[float, float] = (0.7, 0.9)
# Belt-frequency error a `[belt_frequency_map]` leaves by default (Kalico `residual_spread: 0.03`).
BELT_FREQ_MAP_RESIDUAL_SPREAD_PCT: float = 3.0
# One stretch term cancels one mode. Another mode within this fraction of the belt mode and above
# this share of its amplitude (Kalico `ring_analysis.judge_modes`: gantry racking on Y is the usual
# one) means the mapped figure cannot be trusted beyond the no-map one.
SECOND_MODE_NEAR_FRACTION: float = 0.35
SECOND_MODE_AMPLITUDE_SHARE: float = 0.15

# Feature status in the Kalico firmware. `built` means the code exists on the AWD closed-loop FOC
# branch; it does not mean hardware-verified. Keys are `kinematics.*` spec fields, or
# `input_shaper:<id>` for a smoother.
KALICO_FEATURE_STATUS: dict[str, dict[str, object]] = {
    "input_shaper:smooth_flatness": {
        "label": "SMOOTH_FLATNESS (single zero)",
        "built": True,
        "note": (
            "An exact zero is only as good as the frequency it sits at. Over Kalico's default "
            "+/-5% belt-frequency spread across the bed its residual reaches about 6% and it keeps "
            "about four fifths of its acceleration (over +/-12.3% it reaches about 15% and Kalico's "
            "calibrator rejects it). Its stretch term is what the usable-acceleration figures are "
            "for: on a +/-5% bed about 1.25x without a map, 1.4-1.6x with one good to +/-3% and "
            "1.9-2.0x at +/-2% in Kalico's fine-detail check (its corner rule says more and is an "
            "upper estimate)."
        ),
    },
    "input_shaper:smooth_flatness_zvd": {
        "label": "SMOOTH_FLATNESS_ZVD (double zero)",
        "built": True,
        "note": (
            "Robust low-ringing smoother (under 3% residual even over +/-12.3%). About three quarters "
            "of MZV's acceleration when fitted over the default +/-5% bed spread (two thirds over "
            "+/-12.3%) for roughly half the ringing; it does not raise acceleration."
        ),
    },
    "input_shaper:smooth_flatness_ei": {
        "label": "SMOOTH_FLATNESS_EI (split zeros)",
        "built": True,
        "note": "Robust over +/-20% (under 4.5% residual), lowest motor acceleration overhead (1.09x).",
    },
    "notch_filter_hz": {
        "label": "TMC4671 BIQUAD_T notch",
        "built": True,
        "note": (
            "Loop-stability device inside the velocity loop. No effect on recommended acceleration; "
            "in Kalico's simulator it roughly halved belt-mode damping (0.13 to 0.07) and lowered "
            "the coupled mode about 7%, with no corner-error benefit."
        ),
    },
    "awd_sync_mode": {
        "label": "AWD position equalizer / torque mirror",
        "built": True,
        "note": "Four-motor (AWD) builds only.",
    },
    "symmetric_feedforward": {
        "label": "Velocity / acceleration feedforward (0x67 / 0x65)",
        "built": True,
        "note": (
            "The feedforward built into the MCU (ff_source: internal) is built for a leader/follower "
            "pair only. PrintSim has no switch for it; FOC results assume the tracking set by "
            "servo_pos_bw_hz."
        ),
    },
    "foc_ff_source": {
        "label": "Host-computed feedforward table (ff_source: host_table)",
        "built": True,
        "note": (
            "Look-ahead, two-mass feedforward computed on the host and played back by the MCU, on "
            "AWD (position_equalizer) and 2WD (sync_mode: feedforward). It is what lets an FOC drive "
            "follow a stretch-compensating kernel; with the internal feedforward those kernels come "
            "out at 0.7-0.9x of smooth_mzv. Compiled for the host test builds only, never run on a board."
        ),
    },
    "belt_freq_map": {
        "label": "Belt-frequency map ([belt_frequency_map])",
        "built": True,
        "note": (
            "A measured grid of belt frequencies; the step generator scales smooth_flatness's "
            "stretch term to the frequency where the toolhead is. Reduces single-zero smooth_flatness's "
            "frequency-spread error to the map residual (default +/-3%, removing its unmapped robustness "
            "derate) and adds usable acceleration: on Kalico's default +/-5% bed about 1.25x without "
            "it, 1.4-1.6x with a map good to +/-3% and 1.9-2.0x at +/-2% on fine detail in Kalico's "
            "simulator (on a +/-12.3% bed none without it, and the map buys more), less if a second "
            "resonance carries 30% or more of the nozzle's motion. Tested "
            "as a small library built from the step generator sources, not inside a live Klipper."
        ),
    },
    "smoother_window_belt_periods": {
        "label": "SMOOTH_FLATNESS smoothing window (smoother_window_x / _y)",
        "built": True,
        "note": (
            "Window in belt periods (0.30-1.50, default 0.70). Shorter rounds corners less, lets "
            "more of a belt-frequency error through as ringing and raises the motor acceleration "
            "(kernel L1 norm 1.17x at 0.70, 1.64x at 0.60, 2.0x at 0.55)."
        ),
    },
    "lpv_workspace_scheduling": {
        "label": "Bed-map (LPV) smoother scheduling",
        "built": False,
        "note": (
            "Restores single-zero SMOOTH_FLATNESS to its tuned score (about ZV level). On the robust "
            "kernels it is worth about a quarter more acceleration, still below MZV."
        ),
    },
    "pin_rotor_ff": {
        "label": "Rotor recoil cancellation (pin-rotor feedforward)",
        "built": True,
        "note": (
            "Planned two-mass belt-reaction rotor pinning in host_table (ff_table_recoil_gain, "
            "default 1.0) plus opt-in zero-extra-SPI in-ISR 2-mass oscillator for ff_source: "
            "internal (tmc4671_sync_config_recoil; closed-loop DOB rejected on 1,000-line encoders "
            "due to idle quantization buzz). Bounded by removing the motor's compliance share "
            "(at most about +11% frequency, +23% acceleration); half is credited. Simulation only, "
            "not hardware-verified."
        ),
    },
    "mode_space_torque_ff": {
        "label": "Mode-space torque feedforward",
        "built": True,
        "note": (
            "CoreXY off-diagonal belt-branch decoupling across step generation "
            "([belt_frequency_map] corexy_cross_coupling_gain + kin_shaper.c "
            "input_shaper_set_cross_map) and host FF tables ([tmc4671_sync] mode_space_ff). "
            "Affects corner cross-coupling and ballbar figures only, not recommended acceleration. "
            "Simulation only, not hardware-verified."
        ),
    },
    "toolhead_imu_active_damping": {
        "label": "Toolhead IMU active damping",
        "built": False,
        "note": (
            "No printer precedent; needs a 4 kHz loop with under about 0.78 ms end-to-end delay. "
            "No effect on recommended acceleration."
        ),
    },
}

# `kinematics.*` switches that select a feature the firmware does not have.
UNBUILT_KALICO_FEATURES: tuple[str, ...] = tuple(
    key for key, info in KALICO_FEATURE_STATUS.items() if not info["built"] and ":" not in key
)

# Usable acceleration (mm/s^2) at a 100 um corner-error limit on the four-motor Monolith with
# feedforward, from Kalico's `--machines` suite, by FOC position-loop bandwidth (Hz):
# (smooth_mzv, smooth_flatness_zvd). Quoted in diagnostics; not used in any calculation.
KALICO_USABLE_ACCEL_BY_POS_BW_HZ: dict[float, tuple[float, float]] = {
    25.0: (21000.0, 62500.0),
    50.0: (42500.0, 42500.0),
    100.0: (70000.0, 24500.0),
}


def kalico_feature_status_payload() -> list[dict[str, object]]:
    """JSON-ready feature status list for the API / MCP catalogs and the Studio."""
    return [
        {"id": key, "label": info["label"], "built": bool(info["built"]), "note": info["note"]}
        for key, info in KALICO_FEATURE_STATUS.items()
    ]

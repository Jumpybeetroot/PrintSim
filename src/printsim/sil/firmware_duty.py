"""Multi-rate repeated-job heating from per-motor current integrals.

Each minute starts with a new controller and motor replay at that minute's
winding and case temperatures. Between replays only the thermal states
advance, with the observed mean-square vector current and a live copper R(T).
"""

from __future__ import annotations

import math

import numpy as np


def advance_heat(thermal, r25, ambient_c, winding, case, current2, seconds, limit_c):
    """Exact affine two-node flow at fixed cycle-mean i², checked every second."""
    from scipy.linalg import expm

    cw, cs = thermal.c_winding_j_per_k, thermal.c_stator_j_per_k
    g, a = 1.0 / thermal.r_ws_k_per_w, 1.0 / thermal.r_sa_k_per_w
    alpha = thermal.copper_tempco_per_k
    start = np.array([winding, case], dtype=float) - ambient_c
    state = np.vstack([start, np.ones(4), np.zeros((2, 4))])
    if not math.isfinite(seconds) or not 0.0 < seconds <= 60 or seconds != int(seconds):
        raise ValueError("Thermal block needs 1 to 60 whole seconds")
    maps = []
    for rms2 in current2:
        power = rms2 * r25
        intercept = power * (1.0 + alpha * (ambient_c - 25.0))
        slope = power * alpha
        # winding and case rise above ambient, unit source, copper J,
        # signed rejected J. Integrate heat by the same flow as the state.
        maps.append(
            expm(
                np.array(
                    [
                        [(slope - g) / cw, g / cw, intercept / cw, 0.0, 0.0],
                        [g / cs, -(g + a) / cs, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0],
                        [slope, 0.0, intercept, 0.0, 0.0],
                        [0.0, a, 0.0, 0.0, 0.0],
                    ]
                )
            )
        )
    flow = np.stack(maps)
    peak = float(max(winding))
    elapsed = 0.0
    for _ in range(int(seconds)):
        state = np.einsum("ijk,ki->ji", flow, state)
        elapsed += 1
        peak = max(peak, float(state[0].max() + ambient_c))
        if peak >= limit_c:
            break
    residual = state[3] - state[4] - cw * (state[0] - start[0]) - cs * (state[1] - start[1])
    if not np.isfinite(state).all() or np.any(abs(residual) > 1.0e-8 * np.maximum(1.0, abs(state[3]))):
        raise ArithmeticError("Duty heat balance failed")
    return dict(
        seconds=elapsed,
        winding_c=(state[0] + ambient_c).tolist(),
        case_c=(state[1] + ambient_c).tolist(),
        peak_winding_c=peak,
        copper_j=float(sum(state[3])),
        ambient_j=float(sum(state[4])),
        max_residual_j=float(max(abs(residual))),
    )


def run_duty(inputs, minutes, replay):
    """Warm only the thermal nodes between closed mechanical trajectory replays."""
    if any(steps.size and steps[-1] for steps in inputs.motion.edge_counts):
        raise ValueError("Repeated duty requires both belts to return to their starting step")
    cfg = inputs.advanced
    winding = [cfg.initial_c] * 4
    case = winding.copy()
    peak = cfg.initial_c
    energy = rejected = duration = max_residual = 0.0
    history = []
    runs = []
    while True:
        row = replay(inputs, (winding, case))
        row["name"] = f"{duration:g} s"
        state = row["duty_probe"]
        m = row["metrics"]
        peak = max(peak, m["peak_winding_c"])
        history.append(
            dict(
                t_s=duration,
                boards=row["boards"],
                winding_c=winding,
                case_c=case,
                mean_square_a2=state["mean_square_a2"],
                peak_winding_c=m["peak_winding_c"],
                peak_current_a=m["peak_current_a"],
                metrics=m,
                samples=len(row["samples"]),
                observation_sha256=row.get("metrology", {}).get("trace_sha256"),
                rms_error_um=m["rms_error_um"],
                peak_requested_v=m["peak_requested_v"],
                trace_sha256=row["trace_sha256"],
            )
        )
        if duration == 0 or duration >= minutes * 60 or not row["passed"] or peak >= cfg.winding_limit_c:
            runs.append(row)
        if not row["passed"] or duration >= minutes * 60 or peak >= cfg.winding_limit_c:
            break
        block = advance_heat(
            cfg.thermal,
            inputs.parameters.r_phase_ohm,
            cfg.ambient_c,
            winding,
            case,
            state["mean_square_a2"],
            min(60, minutes * 60 - duration),
            cfg.winding_limit_c,
        )
        duration += block["seconds"]
        winding, case = block["winding_c"], block["case_c"]
        peak = max(peak, block["peak_winding_c"])
        energy += block["copper_j"]
        rejected += block["ambient_j"]
        max_residual = max(max_residual, block["max_residual_j"])
    if peak >= cfg.winding_limit_c and runs[-1]["passed"]:
        runs[-1].update(
            passed=False, reason="Repeated-job winding temperature reached the configured limit"
        )
    return runs, dict(
        requested_minutes=minutes,
        elapsed_s=duration,
        peak_winding_c=peak,
        history=history,
        copper_j=energy,
        ambient_j=rejected,
        max_residual_j=max_residual,
        refresh_s=60,
        period_s=state["duration_s"],
    )

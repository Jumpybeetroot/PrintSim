"""Cross-check the belt simulator's span flapping model against an Exudyn ANCF cable (desktop only).

PrintSim's belt drive simulator (``fea/belt_drive_sim.py``) gives every free belt span Galerkin sine
shapes of a string with bending stiffness. This script builds the same span as an independent
geometrically nonlinear beam in Exudyn (Gerstmayr, *Multibody Syst. Dyn.* 60:533, 2024): a 2D ANCF
cable (``ObjectANCFCable2D``) pinned at one end, pulled by the belt tension at the other (free to
slide along the span, held sideways), kicked sideways at mid-span, then left to ring. The mid-span
ringing frequency is compared with ``span_flap_frequencies_hz`` for the same tension, mass per
length, axial and bending stiffness.

Needs ``exudyn`` (``uv pip install exudyn``); it is not a PrintSim dependency.

    uv run python scripts/crosscheck_belt_sim_exudyn.py            # table for 6 mm GT2 spans
    uv run python scripts/crosscheck_belt_sim_exudyn.py --json
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

# 6 mm GT2 glass-cord belt as PrintSim's belt model gives it at 9 N on corexy_voron_style
# (resolve_belt linear mass, belt_tangent_ea_fn at pretension, Tet10 bending stiffness).
GT2_6MM = {"mu_kg_m": 0.0083, "ea_n": 22511.0, "ei_nm2": 1.15e-5}


def exudyn_span_frequency_hz(
    tension_n: float,
    span_m: float,
    *,
    mu_kg_m: float,
    ea_n: float,
    ei_nm2: float,
    n_elements: int = 24,
    t_end_s: float | None = None,
    dt_s: float = 2e-5,
) -> float:
    """First flapping frequency of a pretensioned span from an Exudyn ANCF cable ring-down (Hz)."""
    import exudyn as exu
    from exudyn.beams import GenerateStraightLineANCFCable2D
    from exudyn.itemInterface import (
        Force,
        MarkerNodePosition,
        ObjectANCFCable2D,
        SensorNode,
    )

    sc = exu.SystemContainer()
    mbs = sc.AddSystem()
    cable = ObjectANCFCable2D(
        physicsMassPerLength=mu_kg_m,
        physicsBendingStiffness=ei_nm2,
        physicsAxialStiffness=ea_n,
        physicsBendingDamping=0.0,
        physicsAxialDamping=0.0,
        useReducedOrderIntegration=0,
    )
    nodes, _objs, _loads, _pos, _cons = GenerateStraightLineANCFCable2D(
        mbs,
        [0.0, 0.0, 0.0],
        [span_m, 0.0, 0.0],
        n_elements,
        cable,
        fixedConstraintsNode0=[1, 1, 0, 0],  # pinned
        fixedConstraintsNode1=[0, 1, 0, 0],  # held sideways, free to slide along the span
    )
    m_end = mbs.AddMarker(MarkerNodePosition(nodeNumber=nodes[-1]))
    mbs.AddLoad(Force(markerNumber=m_end, loadVector=[tension_n, 0.0, 0.0]))

    mid = nodes[len(nodes) // 2]
    m_mid = mbs.AddMarker(MarkerNodePosition(nodeNumber=mid))
    kick_s = 1.0e-3
    kick_n = 0.02 * tension_n

    def _kick(mbs_, t, load):  # noqa: ARG001 - Exudyn user-function signature
        return [0.0, kick_n if t < kick_s else 0.0, 0.0]

    mbs.AddLoad(Force(markerNumber=m_mid, loadVector=[0.0, 0.0, 0.0], loadVectorUserFunction=_kick))
    sens = mbs.AddSensor(
        SensorNode(nodeNumber=mid, storeInternal=True, outputVariableType=exu.OutputVariableType.Position)
    )
    mbs.Assemble()

    c = math.sqrt(tension_n / mu_kg_m)
    f_guess = c / (2.0 * span_m)
    t_end = float(t_end_s) if t_end_s else max(0.08, 16.0 / f_guess)

    sim = exu.SimulationSettings()
    sim.timeIntegration.numberOfSteps = int(round(t_end / dt_s))
    sim.timeIntegration.endTime = t_end
    sim.timeIntegration.verboseMode = 0
    sim.timeIntegration.newton.useModifiedNewton = True
    sim.timeIntegration.generalizedAlpha.spectralRadius = 0.98
    sim.solution.file.write = False
    sim.solution.sensors.writePeriod = dt_s
    sim.show.statistics = False
    sim.show.computationTime = False

    # Static pretension first, then ring down from the stretched straight state.
    stat = exu.SimulationSettings()
    stat.staticSolver.verboseMode = 0
    stat.solution.file.write = False
    exu.SolveStatic(mbs, stat)
    q = mbs.systemData.GetODE2Coordinates()
    mbs.systemData.SetODE2Coordinates(coordinates=q, configuration=exu.ConfigurationType.Initial)
    exu.SolveDynamic(mbs, sim)

    data = np.asarray(mbs.GetSensorStoredData(sens))
    t, y = data[:, 0], data[:, 2]
    keep = t > 3.0 * kick_s
    t, y = t[keep], y[keep]
    y = (y - np.mean(y)) * np.hanning(y.size)
    n_fft = 16 * y.size
    spec = np.abs(np.fft.rfft(y, n=n_fft))
    freqs = np.fft.rfftfreq(n_fft, float(np.mean(np.diff(t))))
    band = (freqs > 0.5 * f_guess) & (freqs < 1.5 * f_guess)
    return float(freqs[band][int(np.argmax(spec[band]))])


def run(cases: list[tuple[float, float]], belt: dict | None = None) -> list[dict]:
    from printsim.fea.belt_drive_sim import span_flap_frequencies_hz

    b = belt or GT2_6MM
    rows = []
    for tension, span in cases:
        f_ps = float(span_flap_frequencies_hz(tension, b["mu_kg_m"], span, b["ei_nm2"], 0.0, 1)[0])
        f_ex = exudyn_span_frequency_hz(tension, span, mu_kg_m=b["mu_kg_m"], ea_n=b["ea_n"], ei_nm2=b["ei_nm2"])
        rows.append(
            {
                "tension_n": tension,
                "span_mm": round(span * 1e3, 1),
                "printsim_f1_hz": round(f_ps, 2),
                "exudyn_f1_hz": round(f_ex, 2),
                "difference_pct": round(100.0 * (f_ps - f_ex) / f_ex, 2),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()
    # Spans of corexy_voron_style (X-run clamp span, Y-run, long return run) at 9 N and 40 N.
    cases = [(t, s) for t in (9.0, 40.0) for s in (0.182, 0.390)]
    rows = run(cases)
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'Tension (N)':>12} {'Span (mm)':>10} {'PrintSim f1 (Hz)':>17} {'Exudyn f1 (Hz)':>15} {'Diff (%)':>9}")
    for r in rows:
        print(
            f"{r['tension_n']:>12.1f} {r['span_mm']:>10.1f} {r['printsim_f1_hz']:>17.2f} "
            f"{r['exudyn_f1_hz']:>15.2f} {r['difference_pct']:>9.2f}"
        )


if __name__ == "__main__":
    main()

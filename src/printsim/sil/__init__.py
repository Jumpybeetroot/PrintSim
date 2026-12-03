"""PrintSim Kalico Software/Firmware-in-the-Loop (SIL/FIL) Virtual Bench.

Couples PrintSim's multiphysics printer plant (extracted from any PrinterSpec YAML)
directly to Kalico's real production Python extras and compiled C firmware
(`src/tmc4671_sync.c`) for end-to-end pre-hardware verification.

Kept strictly outside `wasm_dispatch.py` so Pyodide/Web Studio builds remain
pure-Python and zero-overhead.
"""

from .digital_twin import (
    DigitalTwinConfig,
    DigitalTwinResult,
    simulate_digital_twin,
    write_digital_twin_html,
)
from .dual_board import (
    DualBoardConfig,
    DualBoardResult,
    JitterMatrixReport,
    simulate_dual_board_streaming,
    sweep_usb_jitter_matrix,
)
from .heat_soak import HeatSoakConfig, HeatSoakResult, simulate_heat_soak
from .kalico_bridge import CompiledSyncISR, KalicoBundle, load_kalico_bundle
from .kalico_chelper import CompiledIntegrateSmoother, is_kalico_chelper_available
from .monte_carlo import MonteCarloResult, ToleranceSpec, run_monte_carlo_envelope
from .nonlinear_belt import (
    NonlinearBeltConfig,
    NonlinearBeltResult,
    SlackEnvelopeReport,
    simulate_nonlinear_belt,
    sweep_slack_envelope,
)
from .plant import FaultConfig, PlantParams, SimResult, simulate_2d_coupled_plant
from .runner import BenchReport, ScenarioResult, run_virtual_bench

__all__ = [
    "BenchReport",
    "CompiledIntegrateSmoother",
    "CompiledSyncISR",
    "DigitalTwinConfig",
    "DigitalTwinResult",
    "DualBoardConfig",
    "DualBoardResult",
    "FaultConfig",
    "HeatSoakConfig",
    "HeatSoakResult",
    "JitterMatrixReport",
    "KalicoBundle",
    "MonteCarloResult",
    "NonlinearBeltConfig",
    "NonlinearBeltResult",
    "PlantParams",
    "ScenarioResult",
    "SimResult",
    "SlackEnvelopeReport",
    "ToleranceSpec",
    "is_kalico_chelper_available",
    "load_kalico_bundle",
    "run_monte_carlo_envelope",
    "run_virtual_bench",
    "simulate_2d_coupled_plant",
    "simulate_digital_twin",
    "simulate_dual_board_streaming",
    "simulate_heat_soak",
    "simulate_nonlinear_belt",
    "sweep_slack_envelope",
    "sweep_usb_jitter_matrix",
    "write_digital_twin_html",
]

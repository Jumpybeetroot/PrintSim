"""PrintSim Kalico Software/Firmware-in-the-Loop (SIL/FIL) Virtual Bench.

Couples PrintSim's multiphysics printer plant (extracted from any PrinterSpec YAML)
directly to Kalico's real production Python extras and compiled C firmware
(`src/tmc4671_sync.c`) for end-to-end pre-hardware verification.

Kept strictly outside `wasm_dispatch.py` so Pyodide/Web Studio builds remain
pure-Python and zero-overhead.
"""

from .kalico_bridge import CompiledSyncISR, KalicoBundle, load_kalico_bundle
from .kalico_chelper import CompiledIntegrateSmoother, is_kalico_chelper_available
from .plant import FaultConfig, PlantParams, SimResult, simulate_2d_coupled_plant
from .runner import BenchReport, ScenarioResult, run_virtual_bench

__all__ = [
    "BenchReport",
    "CompiledIntegrateSmoother",
    "CompiledSyncISR",
    "FaultConfig",
    "KalicoBundle",
    "PlantParams",
    "ScenarioResult",
    "SimResult",
    "is_kalico_chelper_available",
    "load_kalico_bundle",
    "run_virtual_bench",
    "simulate_2d_coupled_plant",
]

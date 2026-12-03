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
from .foci_fil import (
    FociMcuConfig,
    FociOuroborosSim,
    FociTraceFrame,
    HostTableKnot,
    ParityComparisonResult,
    compare_c_vs_foci_parity,
)
from .heat_soak import HeatSoakConfig, HeatSoakResult, simulate_heat_soak
from .kalico_bridge import CompiledSyncISR, KalicoBundle, load_kalico_bundle
from .kalico_chelper import CompiledIntegrateSmoother, is_kalico_chelper_available
from .kalico_extruder_mpc import (
    CompiledKalicoExtruder,
    ExtruderMpcBenchResult,
    KalicoMpcSimResult,
    is_kalico_extruder_available,
    run_kalico_extruder_mpc_bench,
    run_real_kalico_mpc_sim,
)
from .klippy_batch import (
    KlippyBatchResult,
    build_stm32h723_mcu_dict,
    generate_dual_ouroboros_batch_cfg,
    is_klippy_batch_available,
    run_klippy_batch,
)
from .monte_carlo import MonteCarloResult, ToleranceSpec, run_monte_carlo_envelope
from .nonlinear_belt import (
    NonlinearBeltConfig,
    NonlinearBeltResult,
    SlackEnvelopeReport,
    simulate_nonlinear_belt,
    sweep_slack_envelope,
)
from .plant import FaultConfig, PlantParams, SimResult, simulate_2d_coupled_plant
from .print_soak import PrintSoakReport, run_print_soak
from .runner import BenchReport, ScenarioResult, run_virtual_bench
from .safety_faults import SafetyFaultMatrixReport, run_safety_fault_matrix
from .stm32_build_check import Stm32BuildAuditReport, run_stm32_build_audit
from .synthetic_hw import (
    DEFAULT_HARDWARE_REALITIES,
    HardwareRealityCase,
    HardwareRealityOutcome,
    HardwareWhatIfReport,
    run_hardware_whatif_matrix,
    synthesize_5pt_belt_map,
    synthesize_klipper_adxl_csv,
)
from .tmc_wire_replay import (
    WireReplaySuiteReport,
    is_tmc_wire_replay_available,
    run_tmc_wire_replay_suite,
)

__all__ = [
    "BenchReport",
    "CompiledIntegrateSmoother",
    "CompiledKalicoExtruder",
    "CompiledSyncISR",
    "DigitalTwinConfig",
    "DigitalTwinResult",
    "DualBoardConfig",
    "DualBoardResult",
    "ExtruderMpcBenchResult",
    "FaultConfig",
    "HeatSoakConfig",
    "HeatSoakResult",
    "JitterMatrixReport",
    "KalicoBundle",
    "KalicoMpcSimResult",
    "KlippyBatchResult",
    "MonteCarloResult",
    "NonlinearBeltConfig",
    "NonlinearBeltResult",
    "PlantParams",
    "ScenarioResult",
    "SimResult",
    "SlackEnvelopeReport",
    "ToleranceSpec",
    "build_stm32h723_mcu_dict",
    "generate_dual_ouroboros_batch_cfg",
    "is_kalico_chelper_available",
    "is_kalico_extruder_available",
    "is_klippy_batch_available",
    "load_kalico_bundle",
    "run_kalico_extruder_mpc_bench",
    "run_klippy_batch",
    "run_monte_carlo_envelope",
    "run_real_kalico_mpc_sim",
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

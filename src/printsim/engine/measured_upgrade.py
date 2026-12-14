"""Transfer a measured starting frequency to a hardware variant of the same printer."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from printsim.engine.evaluator import evaluate_printer
from printsim.fea.adxl_calibration import _prepare_measured_axis
from printsim.fea.shaper_observables import candidate_freqs_hz, firmware_shaper_name
from printsim.schema import PrinterSpec

Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class MeasuredUpgradeRequest(BaseModel):
    """One measured axis and the same declared observable in all three spectra."""

    model_config = ConfigDict(extra="forbid")
    baseline_spec: PrinterSpec
    candidate_spec: PrinterSpec
    axis: Literal["X", "Y"]
    observable: str = "RAW"
    csv_text: str | None = None
    measured_hz: float | None = Field(None, gt=0, allow_inf_nan=False, strict=True)
    filament_id: str = "pla"
    panel_mesh_n: int = Field(3, ge=2, le=8)
    toolhead_rel_pos: tuple[Fraction, Fraction, Fraction] = (0.5, 0.5, 0.5)
    position_ref: Literal["nozzle", "gantry"] = "nozzle"

    @model_validator(mode="after")
    def check_pair(self):
        if (self.csv_text is None) == (self.measured_hz is None):
            raise ValueError("Supply exactly one baseline CSV or measured frequency")
        if self.csv_text is not None and not self.csv_text.strip():
            raise ValueError("The baseline CSV is empty")
        a, b = self.baseline_spec, self.candidate_spec
        if a.architecture != b.architecture:
            raise ValueError("Compare upgrades on the same printer architecture")
        if a.toolhead.resolved_accelerometer_source != b.toolhead.resolved_accelerometer_source:
            raise ValueError("Use the same accelerometer location on both builds")
        for key in ("shaper_firmware", "shaper_ei_defs", "shaper_max_smoothing_mm",
                    "shaper_accel_per_hz_mm_s2", "square_corner_velocity_mm_s",
                    "shaketune_test_max_freq_hz", "shaketune_fix_damping_bugs"):
            if getattr(a.kinematics, key) != getattr(b.kinematics, key):
                raise ValueError(f"Use the same {key} on both builds")
        return self


def adjust_frequency_hz(measured_hz: float, baseline_hz: float, candidate_hz: float) -> float:
    """Assume a common multiplicative frequency bias, for this observable only."""
    if not all(math.isfinite(x) and x > 0 for x in (measured_hz, baseline_hz, candidate_hz)):
        raise ValueError("Frequencies must be finite and positive")
    result = measured_hz * (candidate_hz / baseline_hz)
    if not math.isfinite(result) or result <= 0:
        raise ValueError("Invalid adjusted frequency")
    return result


def compare_measured_upgrade(req: MeasuredUpgradeRequest) -> dict:
    """Simulate both builds at the same position. Never fit to the candidate measurement."""
    observable = firmware_shaper_name(req.observable)
    firmware = req.baseline_spec.kinematics.shaper_firmware

    def read(graph) -> float:
        if graph is None:
            raise ValueError(f"No {req.axis} spectrum available")
        if observable == "RAW":
            return float(graph.peak_freq_hz)
        fits = candidate_freqs_hz(graph, reported=firmware == "klipper")
        if observable not in fits:
            raise ValueError(f"No {observable} fit for {firmware}. Choose RAW or a fitted shaper.")
        return fits[observable]

    def simulate(spec):
        # The CSV reader reproduces SHAPER_CALIBRATE, including Klipper's
        # post-selection frequency handover. A fixed operating shaper bypasses
        # that handover. Compare on the same auto calibration path throughout.
        calibration = spec.kinematics.model_copy(update={"input_shaper": "auto"})
        sim = evaluate_printer(
            spec.model_copy(update={"kinematics": calibration}),
            include_advanced_analysis=False, part_fields=False,
            toolhead_rel_pos=req.toolhead_rel_pos, position_ref=req.position_ref,
            panel_mesh_n=req.panel_mesh_n, filament_id=req.filament_id,
        )
        return read(getattr(sim.modal_fea, f"shaper_graph_{req.axis.lower()}"))

    measured = req.measured_hz
    source = "manual"
    if req.csv_text is not None:
        ctx = _prepare_measured_axis(req.baseline_spec, req.axis, req.csv_text, 200.0)
        measured = read(ctx.meas_graph)
        source = ctx.fit_psd.source_format
    baseline = simulate(req.baseline_spec)
    current = simulate(req.candidate_spec)
    adjusted = adjust_frequency_hz(measured, baseline, current)
    return {
        "axis": req.axis, "observable": observable, "firmware": firmware, "source": source,
        "measured_baseline_hz": measured, "modeled_baseline_hz": baseline,
        "modeled_candidate_hz": current, "adjusted_candidate_hz": adjusted,
        "predicted_change_pct": 100 * (current / baseline - 1),
        "caveat": "The estimate assumes the same mode and proportional error on both builds. "
                  "A sensor move, a different dominant peak or a change in test conditions can invalidate it.",
    }

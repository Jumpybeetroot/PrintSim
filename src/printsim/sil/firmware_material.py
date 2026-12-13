"""Continuation state for postprocessing independently planned XY windows."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .firmware_print import PrintWindow


def material_digest(window: PrintWindow) -> str:
    """Bind score reuse to resolved properties, including optional catalog overrides."""
    from printsim.schema import get_material
    from printsim.thermal.filaments import get_filament
    from .firmware_store import digest

    pressure = window.pressure
    he = window.spec.toolhead.hotend
    fil = get_filament(pressure.filament_id)
    table = {}
    for field in fields(pressure):
        if field.init:
            value = getattr(pressure, field.name)
            table[field.name] = value.tolist() if isinstance(value, np.ndarray) else value
    return digest(
        dict(
            pressure=table,
            flow_limit_mm3_s=window.flow_limit_mm3_s,
            density_kg_m3=fil.density_kg_m3,
            glass_transition_c=fil.glass_transition_c,
            filament_cp=fil.specific_heat_j_kgk,
            block_cp=get_material(he.block_material).specific_heat_j_kgk,
            nozzle_cp=get_material(he.nozzle_material).specific_heat_j_kgk,
        )
    )


@dataclass(frozen=True)
class MaterialState:
    """Snapshot after closing a window's PA preload, before the next source command.

    Serialize with dataclasses.asdict. Negative compression is pullback.
    The modal retraction debt checks adjacency and does not adjust compression.
    """

    source_sha256: str
    partition_sha256: str
    spec_sha256: str
    window_index: int
    window_count: int
    last_line: int
    end_mm: tuple[float, float, float]
    retraction_debt_mm: float
    depositing: bool
    initial_compression_m: float
    compression_m: float
    hotend_c: float
    fan_duty: float
    elapsed_ms: float
    signed_input_mm3: float
    deposited_mm3: float
    ooze_mm3: float
    target_volume_mm3: float
    print_error_cost_mm3: float
    seam_count: int
    material_sha256: str = ""

    def __post_init__(self):
        # Normalise a JSON round trip and reject invalid values before use.
        object.__setattr__(self, "end_mm", tuple(self.end_mm))
        values = (
            *self.end_mm,
            self.retraction_debt_mm,
            self.initial_compression_m,
            self.compression_m,
            self.hotend_c,
            self.fan_duty,
            self.elapsed_ms,
            self.signed_input_mm3,
            self.deposited_mm3,
            self.ooze_mm3,
            self.target_volume_mm3,
            self.print_error_cost_mm3,
        )
        if (
            len(self.end_mm) != 3
            or not all(math.isfinite(x) for x in values)
            or not 0 <= self.fan_duty <= 1
            or self.hotend_c <= -273.15
            or self.elapsed_ms <= 0
            or type(self.depositing) is not bool
            or any(
                type(x) is not int
                for x in (self.window_index, self.window_count, self.last_line, self.seam_count)
            )
            or not 1 <= self.window_index <= self.window_count
            or self.last_line < 1
            or min(
                self.retraction_debt_mm,
                self.deposited_mm3,
                self.ooze_mm3,
                self.target_volume_mm3,
                self.print_error_cost_mm3,
                self.seam_count,
            )
            < 0
        ):
            raise ValueError("Invalid material continuation state")

    def _totals(self, area_mm2):
        stored = (self.compression_m - self.initial_compression_m) * 1000 * area_mm2
        residual = math.fsum((self.signed_input_mm3, -self.deposited_mm3, -self.ooze_mm3, -stored))
        tolerance = 1e-8 + 1e-10 * (self.deposited_mm3 + self.ooze_mm3 + abs(stored))
        if abs(residual) > tolerance:
            raise ValueError("Cumulative signed material volume balance failed")
        target = self.target_volume_mm3
        return dict(
            windows=self.window_index,
            elapsed_ms=self.elapsed_ms,
            signed_input_mm3=self.signed_input_mm3,
            deposited_mm3=self.deposited_mm3,
            ooze_mm3=self.ooze_mm3,
            stored_volume_mm3=stored,
            volume_residual_mm3=residual,
            target_volume_mm3=target,
            print_error_cost_mm3=self.print_error_cost_mm3,
            print_error_pct=100 * self.print_error_cost_mm3 / target if target else None,
            seam_count=self.seam_count,
        )


def check_continuation(window: PrintWindow, samples, previous: MaterialState | None):
    from .firmware_store import digest

    meta = window.metadata
    first = window.segments[0]
    spec_hash = digest(window.spec.model_dump(mode="json"))
    if (
        not window.partition_sha256
        or len(meta["source_sha256"]) != 64
        or meta["xy_sha256"] != hashlib.sha256(window.xy_gcode.encode()).hexdigest()
        or meta["first_line"] != first.line
        or meta["last_line"] != window.segments[-1].line
        or meta["segments"] != len(window.segments)
    ):
        raise ValueError("Inconsistent source window metadata")
    if previous is None:
        if meta["window_index"] != 1:
            raise ValueError("Carry material state from window 1 or resume with its preceding state")
    else:
        if previous.material_sha256 != material_digest(window):
            raise ValueError("Material calibration changed or unknown. Replay from the first window.")
        if (
            meta["source_sha256"] != previous.source_sha256
            or spec_hash != previous.spec_sha256
            or window.partition_sha256 != previous.partition_sha256
            or meta["window_count"] != previous.window_count
        ):
            raise ValueError("Material continuation requires the same source, printer and partition")
        if (
            meta["window_index"] != previous.window_index + 1
            or first.line < previous.last_line
            or math.dist(first.start_mm, previous.end_mm) > 1e-8
            or abs(first.debt_mm - previous.retraction_debt_mm) > 1e-8
        ):
            raise ValueError("Non-adjacent material windows or inconsistent XYZ/retraction boundary")
        previous._totals(window.pressure.filament_area_m2 * 1e6)
    # The interactive summary subsamples the replay. Dropping ticks can move
    # a pressure impulse, a wait or a retract to the wrong source interval.
    times = np.asarray([s["t_ms"] for s in samples], dtype=float)
    if (
        len(times) < 2
        or not np.isfinite(times).all()
        or times[0] <= 0
        or not np.allclose(np.diff(times), times[0], rtol=1e-6, atol=1e-8)
    ):
        raise ValueError("Use the full regularly sampled replay, including its first tick")
    return spec_hash


def continue_material(window: PrintWindow, spec_hash, previous, score, compression_m, trace_end_ms):
    """Close the window with independent signed-input and stored-volume accounting."""
    meta = window.metadata
    first, last = window.segments[0], window.segments[-1]
    metrics = score["metrics"]
    start, end = score["segments"][0]["t0_ms"], score["segments"][-1]["t1_ms"]
    initial = previous.compression_m if previous else -first.debt_mm * 1e-3
    signed_input = math.fsum(s.de_mm for s in window.segments) * score["model"]["filament_area_mm2"]

    def add(key, value):
        return (getattr(previous, key) if previous else 0) + value

    state = MaterialState(
        source_sha256=meta["source_sha256"],
        partition_sha256=window.partition_sha256,
        spec_sha256=spec_hash,
        material_sha256=material_digest(window),
        window_index=meta["window_index"],
        window_count=meta["window_count"],
        last_line=last.line,
        end_mm=last.end_mm,
        retraction_debt_mm=max(0.0, last.debt_mm - last.de_mm),
        depositing=bool(last.deposit_e_mm),
        initial_compression_m=previous.initial_compression_m if previous else initial,
        compression_m=compression_m,
        hotend_c=score["segments"][-1]["hotend_c"],
        fan_duty=score["segments"][-1]["fan_duty"],
        elapsed_ms=add("elapsed_ms", end - start),
        signed_input_mm3=add("signed_input_mm3", signed_input),
        deposited_mm3=add("deposited_mm3", metrics["deposited_mm3"]),
        ooze_mm3=add("ooze_mm3", metrics["ooze_mm3"]),
        target_volume_mm3=add("target_volume_mm3", metrics["target_volume_mm3"]),
        print_error_cost_mm3=add("print_error_cost_mm3", metrics["print_error_cost_mm3"]),
        seam_count=add("seam_count", metrics["seam_count"]),
    )

    def boundary(compression, temp, fan, debt):
        return dict(
            compression_mm=1000 * compression,
            pressure_mpa=window.pressure.pressure_pa(compression) / 1e6,
            hotend_c=temp,
            fan_duty=fan,
            retraction_debt_mm=debt,
        )

    score["boundary"] = dict(
        window_index=state.window_index,
        window_count=state.window_count,
        preroll_ms=max(0.0, start),
        settling_ms=max(0.0, trace_end_ms - end),
        active_ms=end - start,
        start=boundary(
            initial,
            previous.hotend_c if previous else first.temp_c,
            previous.fan_duty if previous else 0.0,
            first.debt_mm,
        ),
        end=boundary(compression_m, state.hotend_c, state.fan_duty, state.retraction_debt_mm),
    )
    score["cumulative"] = state._totals(score["model"]["filament_area_mm2"])
    score["model"]["continuation"] = (
        "Material state follows source commands across windows. XY planning, mechanics and "
        "part deformation restart per window. Synthetic lead-in and settling are excluded."
    )
    return score, state

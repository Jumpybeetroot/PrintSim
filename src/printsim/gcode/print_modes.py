"""Print preview settings and the move limits used by lookahead."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from printsim.gcode.parser import GCodeMove, generate_benchmark_gcode

if TYPE_CHECKING:
    from printsim.schema.printer import KinematicsSpec


PrintMode = Literal["configured", "recommended", "stress"]


class PrintProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    mode: PrintMode = "configured"
    accel_mm_s2: float | None = Field(None, ge=0.01, le=1_000_000, strict=True)
    speed_mm_s: float | None = Field(None, ge=0.01, le=5000, strict=True)
    flow_mm3_s: float | None = Field(None, ge=0.01, le=1000, strict=True)

    @model_validator(mode="after")
    def validate_targets(self) -> Self:
        targets = (self.accel_mm_s2, self.speed_mm_s, self.flow_mm3_s)
        if self.mode == "stress":
            if None in targets:
                raise ValueError("Stress tests require acceleration, speed and flow targets.")
        elif any(v is not None for v in targets):
            raise ValueError("Only stress tests accept motion or flow targets.")
        return self


@dataclass(frozen=True)
class PrintLimits:
    mode: PrintMode
    source: Literal["benchmark", "gcode"]
    accel_mm_s2: float
    speed_mm_s: float
    flow_mm3_s: float | None

    @classmethod
    def resolve(
        cls, profile: PrintProfile | None, kin: KinematicsSpec, *, benchmark: bool,
        achievable_accel_mm_s2: float, motor_velocity_mm_s: float, capacity_mm3_s: float,
    ) -> Self:
        # The design scorecard has always used the conservative cube and raw slicer commands.
        # The interactive preview explicitly supplies a profile, defaulting to configured.
        source = "benchmark" if benchmark else "gcode"
        mode = profile.mode if profile else ("recommended" if benchmark else "configured")
        if mode == "stress":
            assert profile and profile.accel_mm_s2 and profile.speed_mm_s and profile.flow_mm3_s
            return cls(mode, source, profile.accel_mm_s2, profile.speed_mm_s, profile.flow_mm3_s)
        accel = kin.max_accel_mm_s2
        speed = kin.max_velocity_mm_s
        flow = None
        if mode == "recommended":
            # The interactive preview tests the full motion envelope shown in Overview.
            # Only the implicit scorecard cube stays within the configured acceleration.
            # A stalled drive still needs a positive command to diagnose infeasible moves.
            if isfinite(achievable_accel_mm_s2) and achievable_accel_mm_s2 > 0:
                accel = achievable_accel_mm_s2 if profile is not None else min(accel, achievable_accel_mm_s2)
            if motor_velocity_mm_s > 0:
                speed = min(speed, motor_velocity_mm_s)
            flow = 0.98 * capacity_mm3_s
        return cls(mode, source, accel, speed, flow)

    def benchmark_gcode(self, kin: KinematicsSpec, filament_diameter_mm: float) -> str:
        bx, by, _ = kin.build_volume_mm
        layer_height = 0.25
        travel = kin.max_velocity_mm_s
        perimeter = infill = self.speed_mm_s
        if self.mode == "recommended":
            # Preserve the reference cube's separate wall, infill and travel speeds.
            travel = self.speed_mm_s
            flow_speed = float(self.flow_mm3_s or 0) / (0.42 * layer_height)
            infill = max(15.0, min(320.0, travel * 0.85, flow_speed))
            perimeter = max(15.0, min(220.0, travel * 0.65, flow_speed * 0.85))
        # Stress targets are applied to extrusion moves only, including on this cube.
        accel = kin.max_accel_mm_s2 if self.mode == "stress" else self.accel_mm_s2
        return f"M204 S{accel}\n" + generate_benchmark_gcode(
            build_center_xy=(bx * 0.5, by * 0.5),
            size_mm=min(40.0, bx * 0.25, by * 0.25),
            height_mm=15.0,
            layer_height_mm=layer_height,
            print_speed_mm_s=perimeter,
            infill_speed_mm_s=infill,
            travel_speed_mm_s=travel,
            filament_diameter_mm=filament_diameter_mm,
        )

    def prepare_moves(
        self, moves: list[GCodeMove], kin: KinematicsSpec, filament_area_mm2: float,
    ) -> KinematicsSpec:
        """Adjust this run's freshly parsed moves. Keep the actual machine for drive checks."""
        if self.mode == "configured":
            return kin
        assert self.flow_mm3_s is not None
        if self.mode == "recommended":
            for move in moves:
                if move.is_extrusion and self.flow_mm3_s > 0:
                    volume = move.extrude_mm * filament_area_mm2
                    move.feedrate_mm_s = min(
                        move.feedrate_mm_s, self.flow_mm3_s * move.length_mm / volume
                    )
            return kin.model_copy(update={
                "max_velocity_mm_s": self.speed_mm_s, "max_accel_mm_s2": self.accel_mm_s2,
            })

        # Q = v * dV/dx. A short move that never reaches v will also fall short of Q.
        extrusion_ratio = self.flow_mm3_s / (self.speed_mm_s * filament_area_mm2)
        for move in moves:
            if move.is_extrusion:
                move.feedrate_mm_s = self.speed_mm_s
                move.accel_override_mm_s2 = self.accel_mm_s2
                move.extrude_mm = move.length_mm * extrusion_ratio
            elif move.length_mm > 0:
                move.feedrate_mm_s = min(move.feedrate_mm_s, kin.max_velocity_mm_s)
                move.accel_override_mm_s2 = min(
                    move.accel_override_mm_s2 or kin.max_accel_mm_s2, kin.max_accel_mm_s2
                )
        return kin.model_copy(update={
            "max_velocity_mm_s": max(kin.max_velocity_mm_s, self.speed_mm_s),
            "max_accel_mm_s2": max(kin.max_accel_mm_s2, self.accel_mm_s2),
        })

"""Shared request contract for comparing builds on one print."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field


PositiveLimit = Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)]


class PrintBuildLimits(BaseModel):
    id: str = Field(min_length=1, pattern=r"\S")
    max_flow_mm3_s: PositiveLimit
    max_speed_mm_s: PositiveLimit
    max_accel_mm_s2: PositiveLimit
    max_z_speed_mm_s: PositiveLimit | None = None
    max_z_accel_mm_s2: PositiveLimit | None = None
    square_corner_velocity_mm_s: float | None = Field(None, ge=0, allow_inf_nan=False, strict=True)
    filament_diameter_mm: PositiveLimit | None = None


class CompareUpgradePrintRequest(BaseModel):
    gcode_text: str | None = None
    builds: list[PrintBuildLimits] = Field(min_length=1)

    def compare(self) -> dict[str, Any]:
        from printsim.gcode.upgrade_comparison import compare_upgrade_print

        if len({build.id for build in self.builds}) != len(self.builds):
            raise ValueError("Each build must have a unique ID.")
        return compare_upgrade_print(
            self.gcode_text, [build.model_dump(exclude_none=True) for build in self.builds]
        )

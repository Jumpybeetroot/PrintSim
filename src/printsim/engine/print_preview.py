"""An isolated virtual print, shared by the native and in-browser Studio routes."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from printsim.engine.evaluator import evaluate_printer
from printsim.gcode.print_modes import PrintProfile
from printsim.schema import PrinterSpec


class PrintPreviewRequest(PrintProfile):
    spec: PrinterSpec
    gcode_text: str | None = None
    filament_id: str = "pla"
    toolhead_rel_pos: tuple[float, float, float] = (0.5, 0.5, 0.5)
    position_ref: Literal["gantry", "nozzle"] = "nozzle"
    panel_mesh_n: int = Field(3, ge=2, le=10)

    def preview(self) -> dict:
        # Retain the workspace and Kalico analyses that determine the drive envelope.
        # The preview doesn't publish a Studio session or replace the design scorecard.
        report = evaluate_printer(
            self.spec,
            gcode_text=self.gcode_text,
            toolhead_rel_pos=self.toolhead_rel_pos,
            position_ref=self.position_ref,
            filament_id=self.filament_id,
            panel_mesh_n=self.panel_mesh_n,
            part_fields=False,
            print_profile=self,
        )
        return {"virtual_print": report.virtual_print.to_dict()}

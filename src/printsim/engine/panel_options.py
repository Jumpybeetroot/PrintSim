"""Enclosure panel packages offered by the hardware optimizers."""

from typing import NamedTuple

from printsim.schema.printer import FrameSpec, PanelMountingType, PrinterSpec


class PanelConfig(NamedTuple):
    id: str
    label: str
    enclosed: bool
    mounting: PanelMountingType
    material: str
    thickness_mm: float

    def apply(self, spec: PrinterSpec) -> None:
        frame = spec.frame
        frame.enclosed_panels = self.enclosed
        frame.panel_mounting = self.mounting
        frame.panel_material = self.material
        frame.panel_thickness_mm = self.thickness_mm
        frame.bolt_panels_to_gantry = self.mounting == "bolted_structural" and not spec.is_flying_gantry
        if self.mounting == "bolted_structural":
            # The package replaces the installed sheets, including individually configured sides.
            frame.side_panel_material = None
            frame.panel_overrides = {
                face: override for face, override in frame.panel_overrides.items()
                if face == "top" and not frame.top_panel
            }


PANEL_CONFIGS = (
    PanelConfig("open", "open (no panels)", False, "none", "acrylic_pmma", 3.0),
    PanelConfig("clip_3mm_acrylic", "3mm clip acrylic", True, "clip_enclosure", "acrylic_pmma", 3.0),
    PanelConfig("bolted_3mm_al5052", "3mm bolted Al 5052", True, "bolted_structural", "aluminum_5052_sheet", 3.0),
    PanelConfig("bolted_4mm_al5052", "4mm bolted Al 5052", True, "bolted_structural", "aluminum_5052_sheet", 4.0),
    PanelConfig("bolted_5mm_al5052", "5mm bolted Al 5052", True, "bolted_structural", "aluminum_5052_sheet", 5.0),
)


def installed_panel_index(frame: FrameSpec) -> int:
    if not frame.enclosed_panels or frame.panel_mounting == "none":
        return 0
    if frame.panel_mounting == "clip_enclosure":
        return 1
    faces = ("rear", "left", "right", "top") if frame.top_panel else ("rear", "left", "right")
    sheets = {frame.effective_panel_spec(face) for face in faces}
    for i, config in enumerate(PANEL_CONFIGS):
        if config.mounting == frame.panel_mounting and sheets == {(config.material, config.thickness_mm)}:
            return i
    # A custom bolted build gets a distinct "as installed" gene so it can also try each package.
    return len(PANEL_CONFIGS)

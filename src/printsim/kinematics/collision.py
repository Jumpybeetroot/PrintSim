"""Frame envelope clearance and G-code toolpath collision checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from printsim.geometry.builder import AssemblyModel
from printsim.schema import get_profile


@dataclass
class CollisionReport:
    has_collision: bool
    clearance_x_mm: float
    clearance_y_mm: float
    clearance_z_mm: float
    issues: list[str] = field(default_factory=list)
    pose_clearance: dict | None = None

    def to_dict(self) -> dict:
        out: dict = {
            "has_collision": self.has_collision,
            "clearance_x_mm": round(self.clearance_x_mm, 1),
            "clearance_y_mm": round(self.clearance_y_mm, 1),
            "clearance_z_mm": round(self.clearance_z_mm, 1),
            "issues": self.issues,
        }
        if self.pose_clearance is not None:
            out["pose_clearance"] = self.pose_clearance
        return out


def compute_pose_clearance(assembly: AssemblyModel) -> dict:
    """Compute directional clearances (mm) at the current nozzle / gantry pose.

    Evaluates the physical toolhead body, X-beam, XY-joints, corner mounts, frame inner faces,
    and bed surface at ``assembly.toolhead_rel_pos`` using the exact nozzle-offset-compensated
    gantry coordinates (including any unclamped overrun if the requested nozzle position pushes
    the gantry past frame bounds).
    """
    from printsim.geometry._builder_toolhead import (
        resolve_nozzle_offset_m,
        toolhead_offsets_on_actual_mount_m,
    )
    from printsim.geometry.builder import corexy_frame_centerlines_m
    from printsim.schema import resolve_z_probe

    spec = assembly.spec
    nmap = assembly.node_map
    bx, by, bz = [float(v) for v in spec.kinematics.build_volume_mm]
    ex, ey, ez = [float(v) for v in spec.toolhead.envelope_mm]
    rel = getattr(assembly, "toolhead_rel_pos", (0.5, 0.5, 0.5))
    u = float(np.clip(rel[0], 0.0, 1.0))
    v = float(np.clip(rel[1], 0.0, 1.0))
    w_rel = float(np.clip(rel[2], 0.0, 1.0))

    noz_bed_mm = [round(u * bx, 1), round(v * by, 1), round(w_rel * bz, 1)]
    noz_off_m = resolve_nozzle_offset_m(spec)
    noz_dx, noz_dy, noz_dz = [float(c) * 1e3 for c in noz_off_m]

    cog_off_m, _ = toolhead_offsets_on_actual_mount_m(spec)
    cog_dx, cog_dy, cog_dz = [float(c) * 1e3 for c in cog_off_m]
    if spec.architecture != "delta":
        cog_dy += float(resolve_z_probe(spec)["cog_y_shift_mm"])

    th_node = nmap.get(assembly.toolhead_node_id)
    noz_node = nmap.get(assembly.nozzle_node_id)
    bed_node = nmap.get(assembly.bed_node_id)
    th_pos_mm = th_node.position_m * 1e3 if th_node is not None else np.zeros(3)
    noz_world_mm = (
        [round(float(c) * 1e3, 1) for c in noz_node.position_m]
        if noz_node is not None
        else [round(float(th_pos_mm[0] + noz_dx), 1), round(float(th_pos_mm[1] + noz_dy), 1), round(float(th_pos_mm[2] + noz_dz), 1)]
    )

    req_xy_m = getattr(assembly, "requested_gantry_xy_m", None)
    x_tool_req = float(req_xy_m[0]) * 1e3 if req_xy_m is not None else float(th_pos_mm[0])
    y_gantry_req = float(req_xy_m[1]) * 1e3 if req_xy_m is not None else float(th_pos_mm[1])
    z_gantry_mm = float(th_pos_mm[2])

    prof_fr = get_profile(spec.frame.profile)
    prof_up = get_profile(spec.frame.effective_upright_profile)
    bw_mm = float(prof_fr.width_m) * 1e3
    bh_mm = float(prof_fr.height_m) * 1e3
    up_w_mm = float(prof_up.width_m) * 1e3
    xb_prof = get_profile(spec.gantry.x_beam_profile)
    xb_depth_mm = float(xb_prof.width_m) * 1e3
    xb_height_mm = float(xb_prof.height_m) * 1e3

    pose_issues: list[str] = []
    checks: dict[str, float] = {}

    if spec.architecture in ("corexy", "box_cartesian"):
        w_m, d_m, h_m = corexy_frame_centerlines_m(spec)
        w_mm, d_mm, h_mm = w_m * 1e3, d_m * 1e3, h_m * 1e3

        x_in_l = 0.5 * up_w_mm
        x_in_r = w_mm - 0.5 * up_w_mm
        y_in_f = 0.5 * bw_mm
        y_in_r = d_mm - 0.5 * bw_mm
        z_in_t = h_mm - 0.5 * bh_mm

        # Toolhead body extents relative to X-beam centerline (mm).
        # `ez` spans from the nozzle tip (`noz_dz`) upward to the top of the extruder/shroud.
        th_x_l = x_tool_req + (cog_dx - 0.5 * ex)
        th_x_r = x_tool_req + (cog_dx + 0.5 * ex)
        th_y_f = y_gantry_req + min(cog_dy - 0.5 * ey, noz_dy - 10.0)
        th_y_r = y_gantry_req + max(cog_dy + 0.5 * ey, 0.5 * xb_depth_mm)
        th_z_t = z_gantry_mm + max(noz_dz + ez, 0.5 * xb_height_mm)

        left_frame_mm = th_x_l - x_in_l
        right_frame_mm = x_in_r - th_x_r
        # CoreXY frames have an open front door at gantry height: front clearance is against
        # the outer front extrusion / door plane (-0.5 * bw) unless the toolhead reaches into
        # the top-front cross-bar (or gantry_on_top_frame).
        hits_front_bar_z = bool(spec.frame.gantry_on_top_frame) or th_z_t > z_in_t
        y_front_plane = y_in_f if hits_front_bar_z else -0.5 * bw_mm
        front_frame_mm = th_y_f - y_front_plane
        rear_frame_mm = y_in_r - th_y_r

        checks["left_frame_mm"] = round(left_frame_mm, 1)
        checks["right_frame_mm"] = round(right_frame_mm, 1)
        checks["front_frame_mm"] = round(front_frame_mm, 1)
        checks["rear_frame_mm"] = round(rear_frame_mm, 1)

        if not bool(spec.frame.gantry_on_top_frame):
            top_frame_mm = z_in_t - th_z_t
            checks["top_frame_mm"] = round(top_frame_mm, 1)
            if top_frame_mm < 0.0:
                pose_issues.append(
                    f"Top frame collision ({top_frame_mm:.1f} mm): toolhead top hits upper frame at Z = {noz_bed_mm[2]:.0f} mm."
                )

        # XY-joint vs front/rear corner mounts (calibrated to measured Voron/Monolith/VzBot CAD bounds)
        is_awd = spec.gantry.drive_mode == "awd"
        hw_kit = str(spec.resolve_effective_gantry_hardware_kit() or "").lower()
        is_vzbot_kit = "vzbot" in hw_kit
        # Corner mount inward intrusion along Y (measured CAD: Voron/Monolith front +45 mm,
        # rear d - 44 mm; VzBot front +40.5 mm, rear d - 37.3 mm).
        front_mount_y = 40.5 if is_vzbot_kit else 45.0
        rear_mount_y = d_mm - (37.3 if is_vzbot_kit else 44.0)
        # XY-joint Y extents relative to X-beam centerline (measured CAD: Voron/Monolith
        # Y=[-39, +10] mm with idlers forward of X-beam; VzBot Y=[-34, +34] mm).
        xy_front_reach = 34.0 if is_vzbot_kit else max(36.0, 0.5 * xb_depth_mm + 26.0)
        xy_rear_reach = 34.0 if is_vzbot_kit else max(10.0, 0.5 * xb_depth_mm)

        xy_y_front = y_gantry_req - xy_front_reach
        xy_y_rear = y_gantry_req + xy_rear_reach
        xy_front_mount_mm = xy_y_front - front_mount_y
        xy_rear_mount_mm = rear_mount_y - xy_y_rear
        checks["xy_front_mount_mm"] = round(xy_front_mount_mm, 1)
        checks["xy_rear_mount_mm"] = round(xy_rear_mount_mm, 1)

        # Toolhead vs left/right XY-joint inboard faces (x_beam_end_l/r when present)
        xb_l_node = nmap.get("x_beam_end_l") or nmap.get("y_car_l")
        xb_r_node = nmap.get("x_beam_end_r") or nmap.get("y_car_r")
        if xb_l_node is not None and xb_r_node is not None:
            xy_l_in = float(xb_l_node.position_m[0]) * 1e3
            xy_r_in = float(xb_r_node.position_m[0]) * 1e3
            if xy_r_in > xy_l_in + 20.0:
                checks["left_xy_joint_mm"] = round(th_x_l - xy_l_in, 1)
                checks["right_xy_joint_mm"] = round(xy_r_in - th_x_r, 1)
                if th_x_l - xy_l_in < 0.0:
                    pose_issues.append(
                        f"Left XY-joint collision ({th_x_l - xy_l_in:.1f} mm): toolhead ({ex:.0f} mm wide) hits left XY-joint at X = {noz_bed_mm[0]:.0f} mm."
                    )
                if xy_r_in - th_x_r < 0.0:
                    pose_issues.append(
                        f"Right XY-joint collision ({xy_r_in - th_x_r:.1f} mm): toolhead ({ex:.0f} mm wide) hits right XY-joint at X = {noz_bed_mm[0]:.0f} mm."
                    )

        if front_frame_mm < 0.0:
            pose_issues.append(
                f"Front frame collision ({front_frame_mm:.1f} mm): toolhead front hits front extrusion/door at nozzle Y = {noz_bed_mm[1]:.0f} mm."
            )
        if rear_frame_mm < 0.0:
            pose_issues.append(
                f"Rear frame collision ({rear_frame_mm:.1f} mm): X-beam/toolhead hits rear frame at nozzle Y = {noz_bed_mm[1]:.0f} mm "
                f"(nozzle sits {abs(noz_dy):.1f} mm ahead of X-beam, pushing gantry to Y = {y_gantry_req:.1f} mm)."
            )
        if xy_rear_mount_mm < 0.0:
            pose_issues.append(
                f"Rear motor mount collision ({xy_rear_mount_mm:.1f} mm): XY-joints hit rear A/B mounts at nozzle Y = {noz_bed_mm[1]:.0f} mm "
                f"(X-beam pushed back to Y = {y_gantry_req:.1f} mm by {abs(noz_dy):.1f} mm nozzle offset)."
            )
        if xy_front_mount_mm < 0.0:
            pose_issues.append(
                f"Front mount collision ({xy_front_mount_mm:.1f} mm): XY-joints hit front {'AWD motors' if is_awd else 'idlers'} at nozzle Y = {noz_bed_mm[1]:.0f} mm."
            )
        if left_frame_mm < 0.0:
            pose_issues.append(
                f"Left frame collision ({left_frame_mm:.1f} mm): toolhead hits left upright at nozzle X = {noz_bed_mm[0]:.0f} mm."
            )
        if right_frame_mm < 0.0:
            pose_issues.append(
                f"Right frame collision ({right_frame_mm:.1f} mm): toolhead hits right upright at nozzle X = {noz_bed_mm[0]:.0f} mm."
            )

        gantry_clamped_mm = max(
            abs(x_tool_req - float(th_pos_mm[0])),
            abs(y_gantry_req - float(th_pos_mm[1])),
        )
    elif spec.architecture == "cartesian_bedslinger":
        w_mm = max(float(spec.frame.width_mm) - up_w_mm, 80.0)
        h_mm = max(float(spec.frame.height_mm) - bh_mm, 80.0)
        x_in_l = 0.5 * up_w_mm
        x_in_r = w_mm - 0.5 * up_w_mm
        left_frame_mm = (x_tool_req + cog_dx - 0.5 * ex) - x_in_l
        right_frame_mm = x_in_r - (x_tool_req + cog_dx + 0.5 * ex)
        top_frame_mm = (h_mm - 0.5 * bh_mm) - (z_gantry_mm + max(noz_dz + ez, 0.5 * xb_height_mm))
        checks["left_frame_mm"] = round(left_frame_mm, 1)
        checks["right_frame_mm"] = round(right_frame_mm, 1)
        checks["top_frame_mm"] = round(top_frame_mm, 1)
        if left_frame_mm < 0.0:
            pose_issues.append(f"Left upright collision ({left_frame_mm:.1f} mm) at nozzle X = {noz_bed_mm[0]:.0f} mm.")
        if right_frame_mm < 0.0:
            pose_issues.append(f"Right upright collision ({right_frame_mm:.1f} mm) at nozzle X = {noz_bed_mm[0]:.0f} mm.")
        if top_frame_mm < 0.0:
            pose_issues.append(f"Portal top collision ({top_frame_mm:.1f} mm) at nozzle Z = {noz_bed_mm[2]:.0f} mm.")
        gantry_clamped_mm = abs(x_tool_req - float(th_pos_mm[0]))
    else:
        # Delta
        r_bed = 0.5 * min(bx, by)
        dx_r = (u - 0.5) * bx
        dy_r = (v - 0.5) * by
        r_req = math.hypot(dx_r, dy_r)
        radial_margin_mm = r_bed - r_req
        checks["bed_radius_mm"] = round(radial_margin_mm, 1)
        h_mm = max(float(spec.frame.height_mm) - bh_mm, 80.0)
        car_zs = [float(nmap[f"c_{i}"].position_m[2]) * 1e3 for i in range(3) if f"c_{i}" in nmap]
        if car_zs:
            top_car_mm = (h_mm - 30.0) - max(car_zs)
            checks["top_carriage_mm"] = round(top_car_mm, 1)
            if top_car_mm < 0.0:
                pose_issues.append(f"Delta carriage top collision ({top_car_mm:.1f} mm) at Z = {noz_bed_mm[2]:.0f} mm.")
        if radial_margin_mm < -0.5:
            pose_issues.append(
                f"Outside circular delta bed by {abs(radial_margin_mm):.1f} mm (clamped to R = {r_bed:.0f} mm)."
            )
        gantry_clamped_mm = max(0.0, r_req - r_bed)

    # Bed Z contact check
    if bed_node is not None and noz_node is not None:
        bed_top_z_mm = float(bed_node.position_m[2]) * 1e3 + 0.5 * float(spec.bed.plate_thickness_mm)
        noz_above_bed_mm = float(noz_node.position_m[2]) * 1e3 - bed_top_z_mm
        checks["nozzle_to_bed_mm"] = round(noz_above_bed_mm, 1)
        if noz_above_bed_mm < -0.5:
            pose_issues.append(
                f"Nozzle-bed interference ({noz_above_bed_mm:.1f} mm): nozzle drops below bed surface at Z = {noz_bed_mm[2]:.0f} mm."
            )

    # Filter out nozzle_to_bed_mm == 0 at Z=0 from sounding like a collision when >= -0.5
    clearance_vals = [
        val for k, val in checks.items() if k != "nozzle_to_bed_mm" or val < -0.5
    ]
    min_clearance_mm = round(min(clearance_vals), 1) if clearance_vals else 0.0
    has_pose_collision = len(pose_issues) > 0

    return {
        "has_pose_collision": has_pose_collision,
        "min_clearance_mm": min_clearance_mm,
        "clearances_mm": checks,
        "issues": pose_issues,
        "nozzle_bed_mm": noz_bed_mm,
        "nozzle_world_mm": noz_world_mm,
        "nozzle_offset_mm": [round(noz_dx, 1), round(noz_dy, 1), round(noz_dz, 1)],
        "gantry_xy_mm": [round(float(th_pos_mm[0]), 1), round(float(th_pos_mm[1]), 1)],
        "gantry_xy_requested_mm": [round(x_tool_req, 1), round(y_gantry_req, 1)],
        "gantry_clamped_mm": round(gantry_clamped_mm, 1),
    }


def check_frame_clearance(assembly: AssemblyModel) -> CollisionReport:
    """Verify toolhead & bed stay clear of frame extrusions across the full build volume."""
    spec = assembly.spec
    fw, fd, fh = spec.frame.width_mm, spec.frame.depth_mm, spec.frame.height_mm
    bx, by, bz = spec.kinematics.build_volume_mm
    ex, ey, ez = spec.toolhead.envelope_mm
    prof = get_profile(spec.frame.profile)
    beam_w = prof.width_m * 1000.0

    issues: list[str] = []

    # Usable interior span after deducting frame beam thickness and toolhead half-widths on both sides
    clear_x = (fw - 2.0 * beam_w) - (bx + ex)
    clear_y = (fd - 2.0 * beam_w) - (by + ey)
    max_z_car = bz
    if spec.architecture == "delta":
        from printsim.kinematics.solvers import inverse_kinematics

        r_bed = 0.5 * min(bx, by)
        cx_bed, cy_bed = 0.5 * bx, 0.5 * by
        r_test = min(r_bed, spec.kinematics.delta_radius_mm)
        max_z_car = bz + spec.kinematics.delta_arm_length_mm
        z_candidates: list[float] = []
        for ang_deg in (90.0, 210.0, 330.0):
            ang = math.radians(ang_deg)
            px = cx_bed + r_test * math.cos(ang)
            py = cy_bed + r_test * math.sin(ang)
            try:
                z_candidates.extend(inverse_kinematics(spec, (px, py, bz)))
            except ValueError:
                pass
        if z_candidates:
            max_z_car = max(z_candidates)
        # Delta tower stack: bed height above base + top carriage/pulley/frame clearances
        carriage_clearance = beam_w + 18.0
        effector_top_clearance = beam_w + 25.0
        clear_z = fh - (max_z_car + carriage_clearance + effector_top_clearance)
    elif (
        spec.architecture == "corexy"
        and bool(spec.frame.gantry_on_top_frame)
        and not spec.is_flying_gantry
    ):
        # Gantry plane IS the top ring (VzBot): parts above the X beam live in the top hat, so the
        # Z budget is the explicit stack bottom ring + bed carriage + build Z + nozzle drop + top-ring
        # half height (VzBot 330 CAD: 20 + 80 + 400 + 54.2 + 10 = 564.2 <= 570 mm, 7.8 mm spare).
        from printsim.schema.overrides import resolve_bed_mount

        nozzle_drop = abs(float(spec.toolhead.nozzle_offset_mm[2]))
        if (
            spec.gantry.effective_x_rail_mount == "top"
            and spec.toolhead.offset_datum_rail_mount != "top"
        ):
            nozzle_drop += 6.0  # builder top-mount datum shift (_attach_toolhead_cog_and_nozzle)
        bed_cfg = resolve_bed_mount(spec)
        # PEI + plate + mount standoff + bed sub-frame extrusion + ~35 mm Z-carriage / bearing-mount drop
        bed_stack = (
            1.0
            + float(spec.bed.plate_thickness_mm)
            + float(bed_cfg.get("standoff_height_mm", 14.0))
            + prof.height_m * 1000.0
            + 35.0
        )
        overhead_z = prof.height_m * 1000.0 * 1.5 + bed_stack + nozzle_drop
        clear_z = fh - (bz + overhead_z)
    else:
        # Z clearance: bed + top frame stack (~85 mm) + build Z + upper toolhead half-height (0.5 * ez)
        overhead_z = 85.0 + 0.5 * ez
        clear_z = fh - (bz + overhead_z)

    if spec.architecture == "cartesian_bedslinger":
        # Bedslinger bed sweeps front-to-back beyond frame depth; frame width still constrains X
        clear_y = fd - (by + 40.0)

    if clear_x < 0:
        issues.append(
            f"X interference: toolhead collides with frame uprights by {abs(clear_x):.1f} mm "
            f"(frame width {fw:.0f}mm too narrow for build X {bx:.0f}mm + toolhead {ex:.0f}mm)."
        )
    if clear_y < 0:
        issues.append(
            f"Y interference: toolhead/gantry collides with front/rear frame by {abs(clear_y):.1f} mm."
        )
    if clear_z < 0:
        if spec.architecture == "delta":
            issues.append(
                f"Z interference: delta frame height {fh:.0f}mm is {abs(clear_z):.1f} mm too short "
                f"for max carriage height {max_z_car:.1f}mm at Z={bz:.0f}mm."
            )
        else:
            issues.append(
                f"Z interference: insufficient frame height by {abs(clear_z):.1f} mm for Z={bz:.0f}mm build height."
            )

    # Check bed fits build volume
    bed_x, bed_y = spec.bed.size_mm
    if bed_x < bx - 1.0 or bed_y < by - 1.0:
        issues.append(
            f"Bed plate ({bed_x:.0f}x{bed_y:.0f}mm) is smaller than build volume ({bx:.0f}x{by:.0f}mm)."
        )

    return CollisionReport(
        has_collision=len(issues) > 0,
        clearance_x_mm=clear_x,
        clearance_y_mm=clear_y,
        clearance_z_mm=clear_z,
        issues=issues,
        pose_clearance=compute_pose_clearance(assembly),
    )


def check_trajectory_bounds(
    assembly: AssemblyModel, points_mm: np.ndarray
) -> list[str]:
    """Check an Nx3 array of toolpath coordinates (mm) against build volume bounds."""
    if points_mm.size == 0:
        return []
    pts = np.atleast_2d(points_mm)
    bx, by, bz = assembly.spec.kinematics.build_volume_mm
    issues: list[str] = []
    min_pt = np.min(pts, axis=0)
    max_pt = np.max(pts, axis=0)
    if assembly.spec.architecture == "delta":
        r_bed = 0.5 * min(bx, by)
        radial_dist = np.hypot(pts[:, 0] - 0.5 * bx, pts[:, 1] - 0.5 * by)
        max_r = float(np.max(radial_dist))
        if max_r > r_bed + 0.5:
            issues.append(
                f"Toolpath radial reach {max_r:.1f} mm exceeds delta circular bed radius {r_bed:.1f} mm"
            )
    else:
        if min_pt[0] < -0.5 or max_pt[0] > bx + 0.5:
            issues.append(f"Toolpath X range [{min_pt[0]:.1f}, {max_pt[0]:.1f}] exceeds [0, {bx:.0f}] mm")
        if min_pt[1] < -0.5 or max_pt[1] > by + 0.5:
            issues.append(f"Toolpath Y range [{min_pt[1]:.1f}, {max_pt[1]:.1f}] exceeds [0, {by:.0f}] mm")
    if min_pt[2] < -0.5 or max_pt[2] > bz + 0.5:
        issues.append(f"Toolpath Z range [{min_pt[2]:.1f}, {max_pt[2]:.1f}] exceeds [0, {bz:.0f}] mm")
    return issues

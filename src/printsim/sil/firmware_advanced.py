"""Optional physical and communication settings for paired firmware experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .firmware_control import ControlConfig
    from .firmware_mechanics import MechanicsConfig
    from .firmware_drive import DriveConfig

from .firmware_supply import SupplyConfig
from .firmware_transport import TransportConfig
from .print_soak import SoakMotorParams
from .virtual_peripherals import TMC4671_MA_PER_LSB


@dataclass(frozen=True)
class AdvancedConfig:
    """A stationary start, motor data, frame choice and two reproducible links."""

    pole_pairs: int
    thermal: SoakMotorParams
    transport: TransportConfig | None
    frame: bool
    ambient_c: float
    initial_c: float
    winding_limit_c: float
    field_weakening: tuple[float, float, float] | None = None

    metrology: bool = False
    ff_polarity: str | None = None
    supply: SupplyConfig | None = None
    bus_limit_v: float | None = None
    control: ControlConfig | None = None
    mechanics: MechanicsConfig | None = None
    drive: DriveConfig | None = None

    def __post_init__(self):
        if self.ff_polarity not in (None, "auto", "same"):
            raise ValueError("Use auto or same for --ff-polarity")
        if self.bus_limit_v is not None:
            if self.supply is None or not math.isfinite(self.bus_limit_v) or self.bus_limit_v <= 0:
                raise ValueError("A positive finite bus limit requires --dynamic-bus")

    @classmethod
    def from_spec(
        cls,
        spec,
        *,
        seed=4671,
        frame=True,
        ambient_c=25.0,
        initial_c=None,
        winding_limit_c=None,
        ideal_transport=False,
        latency_us=250.0,
        jitter_us=125.0,
        stall_us=0.0,
        field_weakening=None,
        metrology=False,
        ff_polarity=None,
        supply=None,
        bus_limit_v=None,
        control=None,
        mechanics=None,
        drive=None,
    ):
        motor = spec.kinematics.xy_stepper
        if motor is None or motor.motor_phases != 2 or not float(motor.pole_pairs).is_integer():
            raise ValueError("The d/q lab requires a two-phase motor with an integer pole-pair count")
        thermal = SoakMotorParams.from_printer_spec(spec, evaluate_masses=False)
        if initial_c is None:
            initial_c = ambient_c
        if winding_limit_c is None:
            winding_limit_c = thermal.max_winding_temp_c
        if not all(
            math.isfinite(t) and -100.0 <= t <= 300.0 for t in (ambient_c, initial_c, winding_limit_c)
        ):
            raise ValueError("Use finite temperatures in the model range [-100, 300] °C")
        if winding_limit_c > thermal.max_winding_temp_c:
            raise ValueError("The lab threshold cannot exceed the motor model's winding limit")
        if field_weakening is not None:
            if (
                len(field_weakening) != 3
                or not all(math.isfinite(v) and v > 0 for v in field_weakening)
                or field_weakening[1] <= field_weakening[0]
            ):
                raise ValueError(
                    "Field weakening requires positive KNEE_MM_S,FULL_MM_S,MAX_MA with FULL > KNEE"
                )
            field_weakening = tuple(field_weakening)
        transport = None
        if not ideal_transport:
            transport = TransportConfig(
                seed=seed, latency_us=latency_us, jitter_us=jitter_us, stall_us=stall_us
            )
        return cls(
            int(motor.pole_pairs),
            thermal,
            transport,
            frame,
            ambient_c,
            initial_c,
            winding_limit_c,
            field_weakening,
            metrology,
            ff_polarity,
            supply,
            bus_limit_v,
            control,
            mechanics,
            drive,
        )

    def new_plant(self, params, clock_hz, **kwargs):
        from .dq_feedback import DQCoreXYFeedback

        if self.supply is not None:
            kwargs["supply"] = self.supply
        factory = DQCoreXYFeedback
        if self.mechanics is not None:
            kwargs["mechanics"] = self.mechanics
        if self.drive is not None:
            from .firmware_drive import SampledDrive

            kwargs["drive"] = self.drive
            factory = SampledDrive
        return factory(
            params,
            clock_hz,
            pole_pairs=self.pole_pairs,
            thermal=self.thermal,
            ambient_c=self.ambient_c,
            initial_c=self.initial_c,
            frame=self.frame,
            **kwargs,
        )

    def describe(self, plant):
        description = dict(
            model="dq-v1",
            physics=plant.model_info(),
            winding_limit_c=self.winding_limit_c,
            transport=asdict(self.transport) if self.transport is not None else None,
        )

        if self.metrology:
            from .firmware_observer import RATE_HZ, WINDOW_S

            description["metrology"] = dict(rate_hz=RATE_HZ, window_s=WINDOW_S)
        if self.bus_limit_v is not None:
            description["bus_limit_v"] = self.bus_limit_v
        return description

    def table_settings(self, sync):
        if self.ff_polarity is None:
            return {}
        # The lab generator emits one entry per tick, like Kalico's default.
        return dict(
            ff_table_policy=dict(
                max_gap_ticks=sync.clamp_ff_table_max_gap_ticks(
                    max(sync.FF_TABLE_DEFAULT_MAX_GAP_TICKS, 4)
                ),
                polarity=sync.FF_TABLE_POLARITIES[self.ff_polarity],
                guard_ticks=sync.FF_TABLE_DEFAULT_GUARD_TICKS,
                min_delta=sync.FF_TABLE_DEFAULT_MIN_DELTA_COUNTS,
            )
        )

    def flux_settings(self, sync, sync_hz, rotation_mm, burst_ma, drivers):
        if self.field_weakening is None:
            return {}
        knee, slope, limit = sync.calc_field_weakening_params(
            sync_hz,
            *self.field_weakening,
            rotation_distance=rotation_mm,
            current_scale_ma_lsb=TMC4671_MA_PER_LSB,
        )
        room = sync.calc_fw_flux_headroom_lsb(burst_ma, drivers)
        if not 0 < limit <= room or slope <= 0:
            raise ValueError("Field weakening exceeds available stator headroom or has zero slope")
        return dict(
            fw_vel_knee=knee,
            fw_slope_q16=slope,
            fw_max_flux_lsb=limit,
            field_weakening=list(self.field_weakening),
        )


def sample_fields(plant, boards):
    row = dict(
        torque_nm=list(plant.torque_nm),
        id_a=list(plant.id_a),
        vd_v=list(plant.vd_v),
        vq_v=list(plant.vq_v),
        flux_lsb=list(plant.flux_lsb),
        frame_um=[v * 1.0e6 for v in plant.frame_m],
        winding_c=list(plant.winding_c),
        case_c=list(plant.case_c),
        resistance_ohm=list(plant.resistance_ohm),
    )
    if getattr(plant, "mechanics", None) is not None:
        row.update(plant.mechanics.sample_fields())
    if hasattr(plant, "drive_fields"):
        row.update(plant.drive_fields())
    if plant.supply is not None:
        dc = plant.supply
        row.update(bus_v=[dc.voltage_v], dc_power_w=[dc.power_w, dc.brake_w], source_a=[dc.source_a])
    if boards[0].transport is not None:
        row.update(
            delivery_us=[b.delivery_us for b in boards], pending_packets=[b.pending_packets for b in boards]
        )
    return row


def advanced_metrics(plant, config, errors):
    if abs(plant.thermal_residual_j) > 1e-8 * max(1.0, abs(plant.copper_loss_j)):
        errors.append("Thermal energy balance failed")
    if plant.peak_winding_c >= config.winding_limit_c:
        errors.append("Winding temperature reached the configured limit")
    metrics = dict(
        peak_winding_c=plant.peak_winding_c,
        peak_id_a=plant.peak_id_a,
        peak_frame_um=plant.peak_frame_m * 1e6,
        thermal_residual_j=plant.thermal_residual_j,
        peak_temperature_rise_c=plant.peak_winding_c - config.initial_c,
        peak_requested_current_a=plant.peak_requested_current_a,
    )
    if config.mechanics is not None:
        metrics.update(plant.mechanics.metrics())
        if abs(metrics["mechanics_residual_j"]) > 1e-8 * max(1.0, abs(plant.motor_work_j)):
            errors.append("Belt energy balance failed")
        if metrics["slack_ticks"]:
            errors.append("Belt lost pretension")
    if config.drive is not None:
        metrics.update(plant.drive_metrics())
    if config.supply is not None:
        metrics.update(plant.supply.metrics())
        if abs(metrics["supply_residual_j"]) > 1e-8 * max(1.0, metrics["load_j"] + metrics["regen_j"]):
            errors.append("DC bus energy balance failed")
        if config.bus_limit_v is not None and metrics["peak_bus_v"] >= config.bus_limit_v:
            errors.append("DC bus voltage reached the configured limit")
    return metrics

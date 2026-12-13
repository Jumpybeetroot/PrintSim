"""Closed-loop virtual peripherals backed by PrintSim's multiphysics plant.

Provides live, incremental physics-backed hardware models for
:mod:`printsim.sil.virtual_mcu` so an unmodified Kalico/Klipper ``klippy.py``
can execute full closed-loop calibration and print workflows against PrintSim:

- **Coupled Structural / Belt / Kinematic Plant** (:class:`VirtualPrinterPlant`):
  CoreXY / AWD-CoreXY / Cartesian kinematics with multi-Z corner tilt
  (3-point ``Z_TILT_ADJUST`` and 4-point ``QUAD_GANTRY_LEVEL``), spatially-varying
  FEA belt natural frequencies ``f(x, y)``, Kelvin-Voigt modal damping, optional
  frame rocking mode, and motor torque/encoder feedback.
- **Virtual Accelerometers** (:class:`VirtualADXL345`, :class:`VirtualLIS2DW`):
  Authentic SPI register maps and Klipper ``sensor_bulk_data`` /
  ``sensor_bulk_status`` streaming driven by the live structural oscillator so
  ``ACCELEROMETER_QUERY``, ``TEST_RESONANCES``, ``SHAPER_CALIBRATE``, and
  ``BELT_STATE_CALIBRATE`` recover PrintSim's structural modes.
- **Virtual Thermistors & Heaters** (:class:`VirtualThermistor`,
  :class:`VirtualThermalPlant`): Exact Klipper Steinhart-Hart / Beta ADC tables
  coupled to a hotend thermal ODE backed by :mod:`printsim.thermal.melt_pde`
  and a heated-bed thermal ODE so ``PID_CALIBRATE``, ``MPC_CALIBRATE``, and
  thermal runaway checks execute closed-loop.
- **Virtual Endstops, Probes & Load Cell** (:class:`VirtualEndstop`,
  :class:`VirtualProbe`, :class:`VirtualLoadCell`): Backed by
  :mod:`printsim.fea.bed_plate_fem` bed warp (gravity + temperature-scaled
  thermal taco) and nozzle-tap Z-compliance so ``G28``, ``QUAD_GANTRY_LEVEL``,
  ``Z_TILT_ADJUST``, ``BED_MESH_CALIBRATE``, ``PROBE_ACCURACY``, BLTouch, and
  HX71x/``load_cell_probe`` run live.
- **Virtual TMC Drivers** (:class:`VirtualTMC2209`, :class:`VirtualTMC5160`,
  :class:`VirtualTMC4671`): Authentic TMC UART/SPI protocols returning live
  ``SG_RESULT`` (with sensorless StallGuard ``DIAG`` triggering), encoder
  position, and FOC ``I_q`` / ``I_d`` registers for ``SYNC_START`` /
  ``DUMP_SYNC``.

Kept strictly outside ``wasm_dispatch.py``.
"""

from __future__ import annotations

import dataclasses
import math
import struct
import threading
from typing import Any

import numpy as np

from printsim.fea.bed_plate_fem import (
    BedPlateFEAResult,
    compute_nozzle_tap_z_deflection_um,
    solve_bed_plate_fem,
)
from printsim.sil.plant import PlantParams
from printsim.thermal.melt_pde import (
    HotendGeometryModel,
    PolymerMeltModel,
    compute_printing_external_conductances,
    solve_hotend_melt_pde,
)

# ---------------------------------------------------------------------------
# Physical & Protocol Constants
# ---------------------------------------------------------------------------

GRAVITY_M_S2 = 9.80665
GRAVITY_MM_S2 = GRAVITY_M_S2 * 1000.0
KELVIN_OFFSET_C = 273.15

# ADXL345 constants matching Kalico klippy/extras/adxl345.py & src/sensor_adxl345.c
ADXL345_DEV_ID = 0xE5
ADXL345_SCALE_XY_MM_S2_PER_LSB = 0.003774 * GRAVITY_MM_S2
ADXL345_SCALE_Z_MM_S2_PER_LSB = 0.003906 * GRAVITY_MM_S2
ADXL345_BYTES_PER_SAMPLE = 5
ADXL345_SAMPLES_PER_BLOCK = 10  # 50 bytes <= MAX_BULK_MSG_SIZE (51)
ADXL345_RATE_CODE_TO_HZ: dict[int, int] = {
    0x08: 25,
    0x09: 50,
    0x0A: 100,
    0x0B: 200,
    0x0C: 400,
    0x0D: 800,
    0x0E: 1600,
    0x0F: 3200,
}

# LIS2DW constants matching Kalico klippy/extras/lis2dw.py & src/sensor_lis2dw.c
LIS2DW_DEV_ID = 0x44
LIS3DH_DEV_ID = 0x33
LIS2DW_SCALE_MM_S2_PER_LSB = GRAVITY_M_S2 * 1.952 / 4.0
LIS2DW_BYTES_PER_SAMPLE = 6
LIS2DW_SAMPLES_PER_BLOCK = 8  # 48 bytes <= MAX_BULK_MSG_SIZE (51)

# TMC4671 constants matching Kalico klippy/extras/tmc4671_sync.py
TMC4671_CHIPINFO_SI_TYPE = 0x34363731  # ASCII "4671"
TMC4671_COUNTS_PER_REV = 65536
TMC4671_MA_PER_LSB = 1.272

# Built-in Klipper thermistor definitions (matching klippy/extras/temperature_sensors.cfg)
THERMISTOR_PRESETS: dict[str, dict[str, float]] = {
    "Generic 3950": {
        "t1": 25.0,
        "r1": 100000.0,
        "t2": 150.0,
        "r2": 1770.0,
        "t3": 250.0,
        "r3": 230.0,
    },
    "ATC Semitec 104NT-4-R025H42G": {
        "t1": 25.0,
        "r1": 100000.0,
        "t2": 160.0,
        "r2": 1074.0,
        "t3": 300.0,
        "r3": 82.78,
    },
    "ATC Semitec 104GT-2": {
        "t1": 20.0,
        "r1": 126800.0,
        "t2": 150.0,
        "r2": 1360.0,
        "t3": 300.0,
        "r3": 80.65,
    },
    "EPCOS 100K B57560G104F": {
        "t1": 25.0,
        "r1": 100000.0,
        "t2": 150.0,
        "r2": 1641.9,
        "t3": 250.0,
        "r3": 226.15,
    },
    "Honeywell 100K 135-104LAG-J01": {
        "t1": 25.0,
        "r1": 100000.0,
        "beta": 3974.0,
    },
}


# ---------------------------------------------------------------------------
# Thermistor ADC Model (exact Klipper Steinhart-Hart / Beta inverse)
# ---------------------------------------------------------------------------


class VirtualThermistor:
    """Exact inverse Klipper thermistor / PT1000 ADC converter."""

    def __init__(
        self,
        sensor_type: str = "Generic 3950",
        *,
        pullup_resistor_ohm: float = 4700.0,
        inline_resistor_ohm: float = 0.0,
        adc_max: int = 4095,
        custom_params: dict[str, float] | None = None,
    ) -> None:
        self.sensor_type = str(sensor_type)
        self.pullup = float(pullup_resistor_ohm)
        self.inline_resistor = float(inline_resistor_ohm)
        self.adc_max = int(adc_max)
        self._is_pt1000 = self.sensor_type.upper() == "PT1000"
        self.c1 = 0.0
        self.c2 = 0.0
        self.c3 = 0.0

        if not self._is_pt1000:
            params = custom_params or THERMISTOR_PRESETS.get(
                self.sensor_type, THERMISTOR_PRESETS["Generic 3950"]
            )
            if "beta" in params:
                self._setup_beta(params["t1"], params["r1"], params["beta"])
            else:
                self._setup_steinhart_hart(
                    params["t1"],
                    params["r1"],
                    params["t2"],
                    params["r2"],
                    params["t3"],
                    params["r3"],
                )

    def _setup_beta(self, t1: float, r1: float, beta: float) -> None:
        inv_t1 = 1.0 / (t1 + KELVIN_OFFSET_C)
        ln_r1 = math.log(r1)
        self.c3 = 0.0
        self.c2 = 1.0 / float(beta)
        self.c1 = inv_t1 - self.c2 * ln_r1

    def _setup_steinhart_hart(
        self,
        t1: float,
        r1: float,
        t2: float,
        r2: float,
        t3: float,
        r3: float,
    ) -> None:
        inv_t1 = 1.0 / (t1 + KELVIN_OFFSET_C)
        inv_t2 = 1.0 / (t2 + KELVIN_OFFSET_C)
        inv_t3 = 1.0 / (t3 + KELVIN_OFFSET_C)
        ln_r1 = math.log(r1)
        ln_r2 = math.log(r2)
        ln_r3 = math.log(r3)
        ln3_r1, ln3_r2, ln3_r3 = ln_r1**3, ln_r2**3, ln_r3**3

        inv_t12, inv_t13 = inv_t1 - inv_t2, inv_t1 - inv_t3
        ln_r12, ln_r13 = ln_r1 - ln_r2, ln_r1 - ln_r3
        ln3_r12, ln3_r13 = ln3_r1 - ln3_r2, ln3_r1 - ln3_r3

        c3 = (inv_t12 - inv_t13 * ln_r12 / ln_r13) / (
            ln3_r12 - ln3_r13 * ln_r12 / ln_r13
        )
        if c3 <= 0.0:
            self._setup_beta(t1, r1, ln_r13 / inv_t13)
            return
        self.c3 = c3
        self.c2 = (inv_t12 - self.c3 * ln3_r12) / ln_r12
        self.c1 = inv_t1 - self.c2 * ln_r1 - self.c3 * ln3_r1

    def temp_c_to_adc_fraction(self, temp_c: float) -> float:
        """Convert temperature [C] to normalized ADC fraction in [0, 1]."""
        if self._is_pt1000:
            # Callendar-Van Dusen linear+quadratic approximation for PT1000
            a_cvd = 3.9083e-3
            b_cvd = -5.775e-7
            r = 1000.0 * (1.0 + a_cvd * temp_c + b_cvd * (temp_c**2))
            r_tot = max(r + self.inline_resistor, 1.0)
            return max(0.0, min(1.0, r_tot / (self.pullup + r_tot)))

        if temp_c <= -KELVIN_OFFSET_C + 1.0:
            return 1.0
        inv_t = 1.0 / (temp_c + KELVIN_OFFSET_C)
        if self.c3:
            y = (self.c1 - inv_t) / (2.0 * self.c3)
            x = math.sqrt((self.c2 / (3.0 * self.c3)) ** 3 + y * y)
            ln_r = math.copysign(abs(x - y) ** (1.0 / 3.0), x - y) - math.copysign(
                abs(x + y) ** (1.0 / 3.0), x + y
            )
        else:
            ln_r = (inv_t - self.c1) / self.c2
        r = math.exp(ln_r) + self.inline_resistor
        return max(0.00001, min(0.99999, r / (self.pullup + r)))

    def adc_fraction_to_temp_c(self, adc_frac: float) -> float:
        """Convert normalized ADC fraction back to temperature [C]."""
        adc = max(0.00001, min(0.99999, float(adc_frac)))
        r = self.pullup * adc / (1.0 - adc) - self.inline_resistor
        if self._is_pt1000:
            a_cvd = 3.9083e-3
            b_cvd = -5.775e-7
            disc = max(0.0, a_cvd * a_cvd - 4.0 * b_cvd * (1.0 - r / 1000.0))
            return (-a_cvd + math.sqrt(disc)) / (2.0 * b_cvd)
        ln_r = math.log(max(r, 1e-6))
        inv_t = self.c1 + self.c2 * ln_r + self.c3 * (ln_r**3)
        return 1.0 / inv_t - KELVIN_OFFSET_C

    def temp_c_to_raw_sum(self, temp_c: float, sample_count: int = 8) -> int:
        """Convert temperature [C] to summed raw MCU ADC counts (``value`` in ``analog_in_state``)."""
        frac = self.temp_c_to_adc_fraction(temp_c)
        sc = max(1, int(sample_count))
        raw_sum = int(round(frac * float(self.adc_max * sc)))
        return max(0, min(65535, raw_sum))


# ---------------------------------------------------------------------------
# Coupled Hotend (melt_pde) + Heated Bed Thermal Plant
# ---------------------------------------------------------------------------


def _default_hotend_geometry(heater_power_w: float = 80.0, ambient_c: float = 25.0) -> HotendGeometryModel:
    return HotendGeometryModel(
        melt_zone_length_m=0.018,
        r_barrel_m=0.001,
        r_orifice_m=0.0002,
        l_orifice_m=0.0006,
        cone_half_angle_deg=30.0,
        r_fil_m=0.000875,
        nozzle_type="standard",
        silicone_sock="silicone_sock",
        heater_power_w=float(heater_power_w),
        t_ambient_c=float(ambient_c),
        part_cooling_cfm=0.0,
    )


def _default_polymer_model() -> PolymerMeltModel:
    return PolymerMeltModel(
        rho_solid_kg_m3=1240.0,
        rho_melt_kg_m3=1080.0,
        cp_solid_j_kgk=1800.0,
        cp_melt_j_kgk=2100.0,
        k_polymer_w_mk=0.16,
        latent_heat_j_kg=35000.0,
        t_g_c=60.0,
        t_m_c=165.0,
        t_m_width_k=12.0,
        t_wet_c=125.0,
        t_core_min_c=175.0,
        t_mean_min_c=190.0,
    )


@dataclasses.dataclass
class HeaterThermalChannel:
    """Two-state thermal ODE (heater block + lagged thermistor sensor)."""

    name: str
    heater_power_w: float = 80.0
    heat_capacity_j_per_k: float = 14.0
    ambient_loss_w_per_k: float = 0.12
    sensor_responsiveness_1_per_s: float = 0.25
    ambient_temp_c: float = 25.0
    fan_loss_gain_w_per_k: float = 0.06
    thermistor: VirtualThermistor = dataclasses.field(
        default_factory=lambda: VirtualThermistor("Generic 3950")
    )
    use_melt_pde: bool = False
    hotend_geom: HotendGeometryModel | None = None
    polymer: PolymerMeltModel | None = None
    max_part_cooling_cfm: float = 6.0

    # Live state
    block_temp_c: float = 25.0
    sensor_temp_c: float = 25.0
    pwm_duty: float = 0.0
    fan_duty: float = 0.0
    volumetric_flow_m3_s: float = 0.0
    last_melt_power_w: float = 0.0
    last_loss_power_w: float = 0.0
    sensor_noise_c_rms: float = 0.0

    # Injectable faults for thermal-runaway / ADC-out-of-range verification
    fault_heater_open: bool = False
    fault_heater_stuck_on: bool = False
    fault_thermistor_open: bool = False
    fault_thermistor_short: bool = False

    def __post_init__(self) -> None:
        if self.use_melt_pde:
            if self.hotend_geom is None:
                self.hotend_geom = _default_hotend_geometry(
                    heater_power_w=self.heater_power_w,
                    ambient_c=self.ambient_temp_c,
                )
            if self.polymer is None:
                self.polymer = _default_polymer_model()

    def _compute_losses_w(self, t_block_c: float) -> tuple[float, float]:
        """Compute (ambient+fan+heatbreak loss [W], melt enthalpy load [W])."""
        dt_amb = max(t_block_c - self.ambient_temp_c, -50.0)
        if self.use_melt_pde and self.hotend_geom is not None and self.polymer is not None:
            cfm = max(0.0, min(1.0, self.fan_duty)) * self.max_part_cooling_cfm
            geom = dataclasses.replace(
                self.hotend_geom,
                t_ambient_c=self.ambient_temp_c,
                part_cooling_cfm=cfm,
            )
            q_flow = max(0.0, float(self.volumetric_flow_m3_s))
            if q_flow > 1e-11 and t_block_c > self.polymer.t_g_c + 20.0:
                # Quantize inputs slightly to hit solve_hotend_melt_pde's built-in cache
                q_quant = round(q_flow, 10)
                t_quant = round(t_block_c, 0)
                res = solve_hotend_melt_pde(
                    q_m3_s=q_quant,
                    t_set_c=t_quant,
                    t_in_c=self.ambient_temp_c,
                    poly=self.polymer,
                    geom=geom,
                    n_r=8,
                    n_z_barrel=10,
                    n_z_cone=4,
                    n_z_orifice=2,
                    n_wall_iters=1,
                )
                return float(res["q_loss_w"]), float(res["q_wall_w"])
            g_b, g_t, g_h = compute_printing_external_conductances(geom, max(t_block_c, self.ambient_temp_c))
            return (g_b + g_t + g_h) * dt_amb, 0.0

        g_tot = self.ambient_loss_w_per_k + self.fan_loss_gain_w_per_k * max(0.0, min(1.0, self.fan_duty))
        q_loss = g_tot * dt_amb
        q_melt = 0.0
        if self.volumetric_flow_m3_s > 0.0:
            # Fallback filament sensible enthalpy [W]
            q_melt = self.volumetric_flow_m3_s * 1240.0 * 1950.0 * max(dt_amb, 0.0)
        return q_loss, q_melt

    def step(self, dt_s: float) -> None:
        """Advance thermal ODE by ``dt_s`` seconds (sub-stepped for unconditional stability)."""
        if dt_s <= 0.0:
            return
        max_sub = 0.05
        n_sub = max(1, int(math.ceil(dt_s / max_sub)))
        h = dt_s / n_sub
        c_inv = 1.0 / max(self.heat_capacity_j_per_k, 0.1)
        resp = max(self.sensor_responsiveness_1_per_s, 1e-4)

        if self.fault_heater_stuck_on:
            eff_duty = 1.0
        elif self.fault_heater_open:
            eff_duty = 0.0
        else:
            eff_duty = max(0.0, min(1.0, self.pwm_duty))
        p_in = self.heater_power_w * eff_duty

        for _ in range(n_sub):
            q_loss, q_melt = self._compute_losses_w(self.block_temp_c)
            self.last_loss_power_w = q_loss
            self.last_melt_power_w = q_melt
            dt_block = (p_in - q_loss - q_melt) * c_inv * h
            self.block_temp_c = max(-50.0, min(600.0, self.block_temp_c + dt_block))
            # Exact exponential update for first-order sensor lag
            alpha = 1.0 - math.exp(-resp * h)
            self.sensor_temp_c += (self.block_temp_c - self.sensor_temp_c) * alpha

    def read_adc_raw_sum(
        self, sample_count: int = 8, rng: np.random.Generator | None = None
    ) -> int:
        if self.fault_thermistor_open:
            return self.thermistor.adc_max * max(1, sample_count)
        if self.fault_thermistor_short:
            return 0
        t_meas = self.sensor_temp_c
        if self.sensor_noise_c_rms > 0.0 and rng is not None:
            t_meas += float(rng.normal(0.0, self.sensor_noise_c_rms))
        return self.thermistor.temp_c_to_raw_sum(t_meas, sample_count=sample_count)


# ---------------------------------------------------------------------------
# Bed Surface & Probe Physics (backed by fea/bed_plate_fem.py)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BedSurfaceModel:
    """Live 2D bed height + multi-Z tilt + nozzle-tap compliance model.

    Evaluates ``z_surface_mm(x_mm, y_mm)`` by combining:
    1. Bilinearly interpolated 2D MITC4 ``BedPlateFEAResult`` gravity + thermal
       taco warp (scaled continuously by live bed temperature).
    2. Multi-Z corner tilt/plane from independent Z steppers (``stepper_z``,
       ``stepper_z1``, ``stepper_z2``, ``stepper_z3``) with initial mechanical
       misalignment ``z_corner_offsets_mm`` so ``QUAD_GANTRY_LEVEL`` and
       ``Z_TILT_ADJUST`` converge genuinely in closed loop.
    3. Elastic Z-compliance under contact probing (Voron Tap / load cell).
    """

    bed_x_mm: float = 300.0
    bed_y_mm: float = 300.0
    bed_fea: BedPlateFEAResult | None = None
    reference_bed_temp_c: float = 110.0
    ambient_temp_c: float = 25.0
    # Optional custom analytical warp [mm] when no BedPlateFEAResult is supplied
    custom_warp_um_fn: Any = None
    # Multi-Z corner locations (x_mm, y_mm) and initial mechanical misalignment [mm]
    z_corner_positions_mm: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.0, 300.0),
        (300.0, 300.0),
        (300.0, 0.0),
    )
    z_corner_offsets_mm: list[float] = dataclasses.field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0]
    )
    # Contact probe deflection & stiffness
    tap_deflection_center_um: float = 12.0
    tap_deflection_corner_um: float = 18.0
    tap_reference_force_n: float = 6.0
    z_stiffness_n_per_mm: float = 500.0  # k_z for load-cell contact force ramp

    @classmethod
    def from_printer_spec(
        cls,
        spec: Any,
        *,
        z_corner_offsets_mm: list[float] | None = None,
        mesh_n: int = 8,
    ) -> "BedSurfaceModel":
        fea_res = solve_bed_plate_fem(spec, mesh_n=mesh_n)
        tap_res = compute_nozzle_tap_z_deflection_um(spec, tap_force_n=6.0)
        bv = spec.kinematics.build_volume_mm
        bx, by = float(bv[0]), float(bv[1])
        c_um = max(float(tap_res["total_center_tap_deflection_um"]), 1.0)
        k_n_mm = (6.0 / (c_um * 1e-3))  # N / mm
        offsets = list(z_corner_offsets_mm) if z_corner_offsets_mm is not None else [0.0, 0.0, 0.0, 0.0]
        return cls(
            bed_x_mm=bx,
            bed_y_mm=by,
            bed_fea=fea_res,
            reference_bed_temp_c=float(getattr(spec.bed, "target_temp_c", 110.0) or 110.0),
            z_corner_positions_mm=((0.0, 0.0), (0.0, by), (bx, by), (bx, 0.0)),
            z_corner_offsets_mm=offsets,
            tap_deflection_center_um=float(tap_res["total_center_tap_deflection_um"]),
            tap_deflection_corner_um=float(tap_res["total_corner_tap_deflection_um"]),
            tap_reference_force_n=6.0,
            z_stiffness_n_per_mm=k_n_mm,
        )

    def warp_mm(self, x_mm: float, y_mm: float, bed_temp_c: float = 25.0) -> float:
        """Evaluate bed plate warp [mm] (gravity + temperature-scaled thermal taco) at (x, y)."""
        if self.custom_warp_um_fn is not None:
            return float(self.custom_warp_um_fn(x_mm, y_mm, bed_temp_c)) * 1e-3
        if self.bed_fea is None:
            return 0.0
        fea = self.bed_fea
        nx = int(fea.grid_nx)
        ny = int(fea.grid_ny)
        if nx < 2 or ny < 2 or len(fea.z_gravity_um) != nx * ny:
            return 0.0

        u = max(0.0, min(1.0, float(x_mm) / max(self.bed_x_mm, 1.0)))
        v = max(0.0, min(1.0, float(y_mm) / max(self.bed_y_mm, 1.0)))
        fx = u * (nx - 1)
        fy = v * (ny - 1)
        ix0 = min(int(math.floor(fx)), nx - 2)
        iy0 = min(int(math.floor(fy)), ny - 2)
        tx = fx - ix0
        ty = fy - iy0

        denom = max(self.reference_bed_temp_c - self.ambient_temp_c, 1.0)
        therm_scale = max(0.0, (bed_temp_c - self.ambient_temp_c) / denom)

        def _val(ix: int, iy: int) -> float:
            idx = iy * nx + ix
            return float(fea.z_gravity_um[idx]) + therm_scale * float(fea.z_thermal_um[idx])

        z_um = (
            (1.0 - tx) * (1.0 - ty) * _val(ix0, iy0)
            + tx * (1.0 - ty) * _val(ix0 + 1, iy0)
            + (1.0 - tx) * ty * _val(ix0, iy0 + 1)
            + tx * ty * _val(ix0 + 1, iy0 + 1)
        )
        return z_um * 1e-3

    def tilt_error_mm(
        self,
        x_mm: float,
        y_mm: float,
        z_stepper_positions_mm: list[float],
    ) -> float:
        """Compute residual gantry/bed tilt height [mm] at (x, y) relative to mean Z.

        For a 4-corner flying gantry (``QUAD_GANTRY_LEVEL``) or 3-leadscrew bed
        (``Z_TILT_ADJUST``), moving ``stepper_z_i`` by ``+dz_i`` reduces corner
        ``i``'s gap error by ``dz_i`` (so effective corner error is
        ``offset_i - (z_i - z_mean)``).
        """
        n_active = min(len(z_stepper_positions_mm), len(self.z_corner_offsets_mm))
        if n_active <= 1:
            return float(self.z_corner_offsets_mm[0]) if self.z_corner_offsets_mm else 0.0

        z_mean = sum(z_stepper_positions_mm[:n_active]) / float(n_active)
        # Effective surface height at each corner i relative to nominal plane:
        # When QGL sees corner i high (surface_z > 0), it adjusts z_i downward or upward
        # depending on kinematics; in Klipper QGL/Z_TILT:
        # A higher probe trigger z at corner i means the bed is closer (higher) at corner i,
        # so Klipper commands stepper_z_i to move by +delta_i (increasing nozzle-bed gap at corner i).
        # Thus effective surface height at corner i = offset_i - (z_i - z_mean).
        eff = [
            float(self.z_corner_offsets_mm[i]) - (float(z_stepper_positions_mm[i]) - z_mean)
            for i in range(n_active)
        ]

        if n_active >= 4:
            # Bilinear interpolation across the 4 gantry corners:
            # Klipper QGL convention: 0=FL(0,0), 1=RL(0,Y), 2=RR(X,Y), 3=FR(X,0)
            u = max(0.0, min(1.0, float(x_mm) / max(self.bed_x_mm, 1.0)))
            v = max(0.0, min(1.0, float(y_mm) / max(self.bed_y_mm, 1.0)))
            return (
                (1.0 - u) * (1.0 - v) * eff[0]
                + (1.0 - u) * v * eff[1]
                + u * v * eff[2]
                + u * (1.0 - v) * eff[3]
            )
        if n_active == 3:
            # Fit exact plane through the 3 Z-tilt anchor positions
            pts = self.z_corner_positions_mm[:3]
            a_mat = np.array([[1.0, p[0], p[1]] for p in pts], dtype=np.float64)
            rhs = np.array(eff[:3], dtype=np.float64)
            try:
                coeffs = np.linalg.solve(a_mat, rhs)
                return float(coeffs[0] + coeffs[1] * x_mm + coeffs[2] * y_mm)
            except np.linalg.LinAlgError:
                return float(sum(eff) / 3.0)
        # 2-point dual-Z tilt along X
        u = max(0.0, min(1.0, float(x_mm) / max(self.bed_x_mm, 1.0)))
        return (1.0 - u) * eff[0] + u * eff[1]

    def tap_compliance_mm(self, x_mm: float, y_mm: float, force_n: float = 6.0) -> float:
        """Elastic downward bed+gantry deflection [mm] under contact probe force."""
        if force_n <= 0.0:
            return 0.0
        u = abs(float(x_mm) / max(self.bed_x_mm, 1.0) - 0.5) * 2.0
        v = abs(float(y_mm) / max(self.bed_y_mm, 1.0) - 0.5) * 2.0
        edge_frac = min(1.0, math.hypot(u, v) / math.sqrt(2.0))
        def_um = (
            (1.0 - edge_frac) * self.tap_deflection_center_um
            + edge_frac * self.tap_deflection_corner_um
        )
        return def_um * (force_n / max(self.tap_reference_force_n, 0.1)) * 1e-3

    def surface_z_mm(
        self,
        x_mm: float,
        y_mm: float,
        z_stepper_positions_mm: list[float],
        bed_temp_c: float = 25.0,
    ) -> float:
        """Total effective bed surface Z height [mm] at (x, y)."""
        return self.warp_mm(x_mm, y_mm, bed_temp_c=bed_temp_c) + self.tilt_error_mm(
            x_mm, y_mm, z_stepper_positions_mm
        )


# ---------------------------------------------------------------------------
# Virtual Endstops, Probes (Tap / Beacon / BLTouch) & Load Cell
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class VirtualEndstopConfig:
    """Physical endstop or probe binding on a virtual MCU GPIO pin."""

    pin: str
    kind: str  # "axis_min", "axis_max", "probe_tap", "probe_beacon", "probe_bltouch", "stallguard"
    axis: str = "x"  # "x", "y", "z"
    trigger_pos_mm: float = 0.0
    invert_pin: bool = False  # False -> pin reads 1 when triggered, True -> 0 when triggered
    probe_offset_x_mm: float = 0.0
    probe_offset_y_mm: float = 0.0
    probe_z_offset_mm: float = 0.0
    tap_force_n: float = 6.0
    repeatability_um: float = 0.0
    bltouch_control_pin: str | None = None
    stallguard_driver_pin: str | None = None
    mcu_name: str = "mcu"


class VirtualBLTouchState:
    """Tracks BLTouch servo control PWM pulses and pin-down / triggered state."""

    def __init__(self) -> None:
        self.pin_down: bool = False
        self.touch_mode: bool = False
        self.alarm: bool = False
        self.triggered: bool = False
        self.last_cmd: str = "pin_up"

    def handle_pwm_pulse_s(self, pulse_width_s: float) -> None:
        """Decode Klipper BLTouch servo pulse width [s] (period = 20 ms)."""
        if pulse_width_s <= 1e-5:
            return
        us = pulse_width_s * 1e6
        if 500.0 <= us <= 850.0:
            # pin_down (~650 us)
            self.pin_down = True
            self.touch_mode = False
            self.triggered = False
            self.alarm = False
            self.last_cmd = "pin_down"
        elif 1000.0 <= us <= 1300.0:
            # touch_mode (~1165 us)
            self.touch_mode = True
            self.last_cmd = "touch_mode"
        elif 1350.0 <= us <= 1650.0:
            # pin_up (~1475 us)
            self.pin_down = False
            self.touch_mode = False
            self.triggered = False
            self.last_cmd = "pin_up"
        elif 1680.0 <= us <= 1900.0:
            # self_test (~1780 us)
            self.pin_down = False
            self.triggered = False
            self.last_cmd = "self_test"
        elif 2050.0 <= us <= 2350.0:
            # reset (~2190 us)
            self.pin_down = False
            self.touch_mode = False
            self.alarm = False
            self.triggered = False
            self.last_cmd = "reset"


@dataclasses.dataclass
class VirtualLoadCell:
    """Virtual HX711/HX717 load-cell ADC + fixed-point SOS filter + trigger state."""

    dout_pin: str
    sclk_pin: str
    sample_rate_hz: float = 80.0
    tare_counts: int = 100_000
    counts_per_gram: float = 500.0
    noise_counts_rms: float = 2.0
    probe_z_offset_mm: float = 0.0
    # Attached MCU state
    oid: int | None = None
    load_cell_probe_oid: int | None = None
    active: bool = False
    start_clock: int = 0
    next_sample_clock: int = 0
    sequence: int = 0
    possible_overflows: int = 0
    pending_bytes: bytearray = dataclasses.field(default_factory=bytearray)
    total_samples: int = 0

    def compute_counts(self, contact_force_n: float, rng: np.random.Generator) -> int:
        grams = max(0.0, float(contact_force_n)) * (1000.0 / GRAVITY_M_S2)
        noise = float(rng.normal(0.0, self.noise_counts_rms)) if self.noise_counts_rms > 0.0 else 0.0
        val = int(round(self.tare_counts + grams * self.counts_per_gram + noise))
        # Clamp to 24-bit signed HX71x range
        return max(-0x800000, min(0x7FFFFF, val))


# ---------------------------------------------------------------------------
# Virtual Accelerometers (ADXL345 & LIS2DW)
# ---------------------------------------------------------------------------


class VirtualADXL345:
    """Virtual ADXL345 SPI accelerometer with Klipper 5-byte bulk packet packing."""

    def __init__(
        self,
        cs_pin: str,
        *,
        data_rate_hz: int = 3200,
        noise_mm_s2_rms: float = 15.0,
        axes_sign: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.cs_pin = cs_pin.upper()
        self.data_rate_hz = int(data_rate_hz)
        self.noise_mm_s2_rms = float(noise_mm_s2_rms)
        self.axes_sign = axes_sign
        self.regs: dict[int, int] = {
            0x00: ADXL345_DEV_ID,  # DEVID
            0x2C: 0x0F,  # BW_RATE (3200 Hz)
            0x2D: 0x00,  # POWER_CTL
            0x31: 0x0B,  # DATA_FORMAT
            0x38: 0x00,  # FIFO_CTL
            0x39: 0x00,  # FIFO_STATUS
        }
        # Bulk query state (managed by VirtualMCU)
        self.oid: int | None = None
        self.spi_oid: int | None = None
        self.active: bool = False
        self.start_clock: int = 0
        self.next_sample_clock: int = 0
        self.sequence: int = 0
        self.possible_overflows: int = 0
        self.pending_bytes = bytearray()
        self.total_samples: int = 0

    def handle_spi(self, tx_data: bytes, accel_mm_s2: tuple[float, float, float]) -> bytes:
        """Process a raw SPI transfer / send transaction against ADXL345 registers."""
        if not tx_data:
            return b""
        cmd = tx_data[0]
        is_read = bool(cmd & 0x80)
        is_multi = bool(cmd & 0x40)
        reg = cmd & 0x3F
        rx = bytearray(len(tx_data))
        if is_read:
            for i in range(1, len(tx_data)):
                r = (reg + (i - 1)) if is_multi else reg
                rx[i] = self._read_reg(r, accel_mm_s2)
        else:
            for i in range(1, len(tx_data)):
                r = (reg + (i - 1)) if is_multi else reg
                val = tx_data[i]
                self.regs[r] = val
                if r == 0x2C:
                    rate = ADXL345_RATE_CODE_TO_HZ.get(val & 0x0F)
                    if rate is not None:
                        self.data_rate_hz = rate
        return bytes(rx)

    def _read_reg(self, reg: int, accel_mm_s2: tuple[float, float, float]) -> int:
        if 0x32 <= reg <= 0x37:
            rx_i, ry_i, rz_i = self._accel_to_raw13(accel_mm_s2)
            raw = struct.pack("<hhh", rx_i, ry_i, rz_i)
            return raw[reg - 0x32]
        if reg == 0x39:
            return min(32, len(self.pending_bytes) // ADXL345_BYTES_PER_SAMPLE)
        return self.regs.get(reg, 0)

    def _accel_to_raw13(self, accel_mm_s2: tuple[float, float, float]) -> tuple[int, int, int]:
        ax = accel_mm_s2[0] * self.axes_sign[0]
        ay = accel_mm_s2[1] * self.axes_sign[1]
        az = accel_mm_s2[2] * self.axes_sign[2]
        rx = max(-4096, min(4095, int(round(ax / ADXL345_SCALE_XY_MM_S2_PER_LSB))))
        ry = max(-4096, min(4095, int(round(ay / ADXL345_SCALE_XY_MM_S2_PER_LSB))))
        rz = max(-4096, min(4095, int(round(az / ADXL345_SCALE_Z_MM_S2_PER_LSB))))
        return rx, ry, rz

    def pack_sample_5bytes(self, accel_mm_s2: tuple[float, float, float]) -> bytes:
        """Pack (ax, ay, az) [mm/s^2] into Kalico's exact 5-byte ADXL345 bulk format."""
        rx, ry, rz = self._accel_to_raw13(accel_mm_s2)
        ux = rx & 0x1FFF
        uy = ry & 0x1FFF
        uz = rz & 0x1FFF
        xlow = ux & 0xFF
        xhigh = (ux >> 8) & 0x1F
        ylow = uy & 0xFF
        yhigh = (uy >> 8) & 0x1F
        zlow = uz & 0xFF
        zhigh = (uz >> 8) & 0x1F
        xzhigh = xhigh | ((zhigh & 0x07) << 5)
        yzhigh = yhigh | (((zhigh >> 3) & 0x03) << 5)  # bit 7 = 0 (valid sample)
        return bytes((xlow, ylow, zlow, xzhigh, yzhigh))


class VirtualLIS2DW:
    """Virtual LIS2DW / LIS3DH SPI accelerometer with 6-byte ``<hhh`` bulk packing."""

    def __init__(
        self,
        cs_pin: str,
        *,
        data_rate_hz: int = 1600,
        noise_mm_s2_rms: float = 12.0,
        axes_sign: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.cs_pin = cs_pin.upper()
        self.data_rate_hz = int(data_rate_hz)
        self.noise_mm_s2_rms = float(noise_mm_s2_rms)
        self.axes_sign = axes_sign
        self.regs: dict[int, int] = {
            0x0F: LIS2DW_DEV_ID,  # WHO_AM_I
            0x20: 0x00,
            0x21: 0x00,
            0x22: 0x00,
            0x23: 0x00,
            0x24: 0x00,
            0x25: 0x00,
            0x2E: 0x00,  # FIFO_CTRL
            0x2F: 0x00,  # FIFO_SAMPLES
        }
        self.oid: int | None = None
        self.spi_oid: int | None = None
        self.active: bool = False
        self.start_clock: int = 0
        self.next_sample_clock: int = 0
        self.sequence: int = 0
        self.possible_overflows: int = 0
        self.pending_bytes = bytearray()
        self.total_samples: int = 0

    def handle_spi(self, tx_data: bytes, accel_mm_s2: tuple[float, float, float]) -> bytes:
        if not tx_data:
            return b""
        cmd = tx_data[0]
        is_read = bool(cmd & 0x80)
        reg = cmd & 0x3F
        rx = bytearray(len(tx_data))
        if is_read:
            for i in range(1, len(tx_data)):
                r = reg + (i - 1)
                if 0x28 <= r <= 0x2D:
                    raw = self.pack_sample_6bytes(accel_mm_s2)
                    rx[i] = raw[r - 0x28]
                elif r == 0x2F:
                    rx[i] = min(32, len(self.pending_bytes) // LIS2DW_BYTES_PER_SAMPLE)
                else:
                    rx[i] = self.regs.get(r, 0)
        else:
            for i in range(1, len(tx_data)):
                self.regs[reg + (i - 1)] = tx_data[i]
        return bytes(rx)

    def pack_sample_6bytes(self, accel_mm_s2: tuple[float, float, float]) -> bytes:
        """Pack (ax, ay, az) [mm/s^2] into LIS2DW left-justified 14-bit ``<hhh`` format."""
        ax = accel_mm_s2[0] * self.axes_sign[0]
        ay = accel_mm_s2[1] * self.axes_sign[1]
        az = accel_mm_s2[2] * self.axes_sign[2]
        # 14-bit left-justified (bottom 2 bits 0) matching LIS2DW_SCALE = 9.80665 * 1.952 / 4
        rx = max(-32768, min(32764, int(round(ax / LIS2DW_SCALE_MM_S2_PER_LSB)) & ~0x3))
        ry = max(-32768, min(32764, int(round(ay / LIS2DW_SCALE_MM_S2_PER_LSB)) & ~0x3))
        rz = max(-32768, min(32764, int(round(az / LIS2DW_SCALE_MM_S2_PER_LSB)) & ~0x3))
        return struct.pack("<hhh", rx, ry, rz)


# ---------------------------------------------------------------------------
# Virtual TMC Stepper & FOC Drivers (TMC2209 UART, TMC5160 SPI, TMC4671 SPI)
# ---------------------------------------------------------------------------


def _tmc_uart_crc8(data: bytes | bytearray) -> int:
    crc = 0
    for b in data:
        v = b
        for _ in range(8):
            if (crc >> 7) ^ (v & 0x01):
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
            v >>= 1
    return crc


def _tmc_uart_strip_serial_bits(bitstream: bytes) -> bytes:
    """Decode 10-bit (start=0, 8 data LSB-first, stop=1) TMC UART bitstream."""
    mval = 0
    for i, b in enumerate(bitstream):
        mval |= b << (8 * i)
    n_bytes = (len(bitstream) * 8) // 10
    out = bytearray()
    for i in range(n_bytes):
        word = (mval >> (i * 10)) & 0x3FF
        out.append((word >> 1) & 0xFF)
    return bytes(out)


def _tmc_uart_add_serial_bits(payload: bytes | bytearray) -> bytes:
    """Encode bytes into Klipper's 10-bit start/stop bit-banged TMC UART frame."""
    out = 0
    pos = 0
    for d in payload:
        out |= ((int(d) << 1) | 0x200) << pos
        pos += 10
    res = bytearray()
    for i in range((pos + 7) // 8):
        res.append((out >> (i * 8)) & 0xFF)
    return bytes(res)


class VirtualTMC2209:
    """Virtual TMC2209 single-wire UART stepper driver with live StallGuard4 ``SG_RESULT``."""

    def __init__(
        self,
        uart_pin: str,
        *,
        uart_address: int = 0,
        axis: str = "x",
        diag_pin: str | None = None,
    ) -> None:
        self.uart_pin = uart_pin.upper()
        self.uart_address = int(uart_address) & 0x03
        self.axis = axis.lower()
        self.diag_pin = diag_pin.upper() if diag_pin else None
        self.ifcnt: int = 0
        self.sg_result: int = 250  # 0..510 (low = high load / stall)
        self.stall_triggered: bool = False
        self.regs: dict[int, int] = {
            0x00: 0x00000100,  # GCONF
            0x01: 0x00000000,  # GSTAT
            0x02: 0x00000000,  # IFCNT
            0x06: (0x21 << 24) | (1 << 6),  # IOIN (version=0x21, pdn_uart=1)
            0x10: 0x00071F10,  # IHOLD_IRUN
            0x11: 20,  # TPOWERDOWN
            0x12: 0xFFFFF,  # TSTEP
            0x13: 0,  # TPWMTHRS
            0x14: 0,  # TCOOLTHRS
            0x40: 0,  # SGTHRS
            0x41: 250,  # SG_RESULT
            0x42: 0,  # COOLCONF
            0x6A: 0,  # MSCNT
            0x6B: 0,  # MSCURACT
            0x6C: 0x10000053,  # CHOPCONF
            0x6F: (1 << 31) | (16 << 16),  # DRV_STATUS (stst=1, cs_actual=16)
            0x70: 0xC10D0024,  # PWMCONF
            0x71: 0,  # PWM_SCALE
            0x72: 0,  # PWM_AUTO
        }

    def update_from_plant(
        self,
        *,
        velocity_mm_s: float,
        load_fraction: float,
        stalled: bool,
        microstep_pos: int = 0,
    ) -> None:
        """Update live ``SG_RESULT``, ``TSTEP``, ``MSCNT``, ``DRV_STATUS``, and ``DIAG``."""
        if stalled:
            self.sg_result = 10
        else:
            # Nominal unloaded SG_RESULT ~ 260, decreasing smoothly with load
            self.sg_result = max(20, min(510, int(round(280.0 * (1.0 - 0.75 * max(0.0, min(1.0, load_fraction)))))))
        sgthrs = self.regs.get(0x40, 0) & 0xFF
        # TMC2209 datasheet: DIAG asserts when SG_RESULT < 2 * SGTHRS
        self.stall_triggered = bool(stalled or (sgthrs > 0 and self.sg_result < 2 * sgthrs))
        self.regs[0x41] = self.sg_result & 0x3FF
        self.regs[0x6A] = int(microstep_pos) & 0x3FF
        speed = abs(velocity_mm_s)
        tstep = 0xFFFFF if speed < 0.05 else max(1, min(0xFFFFF, int(round(12_000_000.0 / (speed * 80.0 * 16.0)))))
        self.regs[0x12] = tstep
        stst_bit = (1 << 31) if speed < 0.05 else 0
        cs_actual = (self.regs.get(0x10, 0x1000) >> 8) & 0x1F
        self.regs[0x6F] = stst_bit | (cs_actual << 16)
        ioin = (0x21 << 24) | (1 << 6) | ((1 << 4) if self.stall_triggered else 0)
        self.regs[0x06] = ioin

    def handle_uart_datagram(self, write_bits: bytes, read_len: int) -> bytes:
        """Process a Klipper ``tmcuart_send`` bit-banged datagram for this address."""
        raw = _tmc_uart_strip_serial_bits(write_bits)
        if len(raw) < 4 or raw[0] not in (0x05, 0xF5):
            return b""
        addr = raw[1] & 0x03
        if addr != self.uart_address:
            return b""
        reg_byte = raw[2]
        is_write = bool(reg_byte & 0x80)
        reg = reg_byte & 0x7F
        if is_write and len(raw) >= 8:
            if _tmc_uart_crc8(raw[:7]) != raw[7]:
                return b""
            val = (raw[3] << 24) | (raw[4] << 16) | (raw[5] << 8) | raw[6]
            self.regs[reg] = val & 0xFFFFFFFF
            self.ifcnt = (self.ifcnt + 1) & 0xFF
            self.regs[0x02] = self.ifcnt
            return b""
        if (not is_write) and len(raw) >= 4:
            if _tmc_uart_crc8(raw[:3]) != raw[3]:
                return b""
            val = self.regs.get(reg, 0) & 0xFFFFFFFF
            resp = bytearray(
                [
                    0x05,
                    0xFF,
                    reg,
                    (val >> 24) & 0xFF,
                    (val >> 16) & 0xFF,
                    (val >> 8) & 0xFF,
                    val & 0xFF,
                ]
            )
            resp.append(_tmc_uart_crc8(resp))
            encoded = _tmc_uart_add_serial_bits(resp)
            if read_len > 0:
                return encoded[:read_len]
            return encoded
        return b""


class VirtualTMC5160:
    """Virtual TMC5160 5-byte pipelined SPI driver with live StallGuard2 ``DRV_STATUS``."""

    def __init__(
        self,
        cs_pin: str,
        *,
        axis: str = "x",
        diag_pin: str | None = None,
    ) -> None:
        self.cs_pin = cs_pin.upper()
        self.axis = axis.lower()
        self.diag_pin = diag_pin.upper() if diag_pin else None
        self.sg_result: int = 500  # 0..1023
        self.stall_triggered: bool = False
        self._last_read_reg: int = 0x00
        self._last_read_val: int = 0
        self.regs: dict[int, int] = {
            0x00: 0x00000004,  # GCONF
            0x01: 0x00000000,  # GSTAT
            0x04: (0x30 << 24),  # IOIN (version=0x30 for TMC5160)
            0x0B: 0x00000000,  # GLOBALSCALER
            0x10: 0x00071F10,  # IHOLD_IRUN
            0x12: 0xFFFFF,  # TSTEP
            0x6A: 0,  # MSCNT
            0x6C: 0x10410153,  # CHOPCONF
            0x6D: 0x00000000,  # COOLCONF
            0x6F: (1 << 31) | (16 << 16) | 500,  # DRV_STATUS (stst, cs_actual, sg_result)
            0x70: 0xC40C001E,  # PWMCONF
        }

    def update_from_plant(
        self,
        *,
        velocity_mm_s: float,
        load_fraction: float,
        stalled: bool,
        microstep_pos: int = 0,
    ) -> None:
        if stalled:
            self.sg_result = 0
        else:
            self.sg_result = max(40, min(1023, int(round(600.0 * (1.0 - 0.80 * max(0.0, min(1.0, load_fraction)))))))
        self.stall_triggered = bool(stalled or self.sg_result == 0)
        self.regs[0x6A] = int(microstep_pos) & 0x3FF
        speed = abs(velocity_mm_s)
        stst_bit = (1 << 31) if speed < 0.05 else 0
        sg_flag = (1 << 24) if self.stall_triggered else 0
        cs_actual = (self.regs.get(0x10, 0x1000) >> 8) & 0x1F
        self.regs[0x6F] = stst_bit | sg_flag | (cs_actual << 16) | (self.sg_result & 0x3FF)

    def handle_spi(self, tx_data: bytes) -> bytes:
        """Process 5-byte pipelined TMC5160 SPI frame."""
        if len(tx_data) < 5:
            return bytes(len(tx_data))
        # Return previously latched read value (standard TMC5160 SPI pipeline)
        spi_status = 0x01 if self.stall_triggered else 0x00
        prev = self._last_read_val & 0xFFFFFFFF
        resp = bytes(
            (
                spi_status,
                (prev >> 24) & 0xFF,
                (prev >> 16) & 0xFF,
                (prev >> 8) & 0xFF,
                prev & 0xFF,
            )
        )
        cmd = tx_data[0]
        is_write = bool(cmd & 0x80)
        reg = cmd & 0x7F
        val = (tx_data[1] << 24) | (tx_data[2] << 16) | (tx_data[3] << 8) | tx_data[4]
        if is_write:
            self.regs[reg] = val & 0xFFFFFFFF
            self._last_read_reg = reg
            self._last_read_val = val & 0xFFFFFFFF
        else:
            self._last_read_reg = reg
            self._last_read_val = self.regs.get(reg, 0) & 0xFFFFFFFF
        return resp


class VirtualTMC4671:
    """Virtual TMC4671 5-byte direct SPI FOC servo controller with live encoder & I_q."""

    def __init__(
        self,
        cs_pin: str,
        *,
        axis: str = "x",
        role: str = "leader",
        n_pole_pairs: int = 50,
        motor_type: int = 2,  # 2 = 2-phase stepper
        rotation_distance_mm: float = 40.0,
        ma_per_lsb: float = TMC4671_MA_PER_LSB,
        mcu_name: str = "mcu",
    ) -> None:
        self.cs_pin = cs_pin.upper()
        self.mcu_name = str(mcu_name or "mcu").lower()
        self.axis = axis.lower()
        self.role = role
        self.rotation_distance_mm = float(rotation_distance_mm)
        self.ma_per_lsb = float(ma_per_lsb)
        # Multiplexed sub-register banks: (data_reg, addr_idx) -> u32
        self.subregs: dict[tuple[int, int], int] = {
            (0x00, 0): TMC4671_CHIPINFO_SI_TYPE,  # CHIPINFO_SI_TYPE = "4671"
            (0x00, 1): 0x00010000,  # CHIPINFO_SI_VERSION
            (0x00, 2): 0x20240101,
            (0x00, 3): 0x00000000,
            (0x00, 4): 0x00000000,
            (0x00, 5): 0x00000001,
            (0x02, 0): (32768 << 16) | 32768,  # ADC_I1_RAW_ADC_I0_RAW (midpoint)
        }
        self.v_bus_v: float = 48.0
        self.voltage_scale_ratio: float = 48.667
        self.winding_connected = True
        self.winding_resistance_ohm = 1.2
        self.winding_inductance_h = 0.0016
        self.regs: dict[int, int] = {
            0x01: 0,  # CHIPINFO_ADDR
            0x03: 0,  # ADC_RAW_ADDR
            0x1B: ((int(motor_type) & 0xFF) << 16) | (int(n_pole_pairs) & 0xFFFF),
            0x26: 4000,  # ABN_DECODER_PPR
            0x27: 0,  # ABN_DECODER_COUNT
            0x4E: 0,  # CONFIG_ADDR
            0x5E: 2750,  # PID_TORQUE_FLUX_LIMITS (~3.5 A)
            0x60: 200_000,  # PID_VELOCITY_LIMIT
            0x63: 3,  # MODE_RAMP_MODE_MOTION (3 = position_mode)
            0x64: 0,  # PID_TORQUE_FLUX_TARGET
            0x65: 0,  # PID_TORQUE_FLUX_OFFSET
            0x66: 0,  # PID_VELOCITY_TARGET
            0x67: 0,  # PID_VELOCITY_OFFSET
            0x68: 0,  # PID_POSITION_TARGET
            0x69: 0,  # PID_TORQUE_FLUX_ACTUAL
            0x6A: 0,  # PID_VELOCITY_ACTUAL
            0x6B: 0,  # PID_POSITION_ACTUAL
            0x6D: 0,  # PID_ERROR_ADDR
            0x6F: 0,  # INTERIM_ADDR
            0x7C: 0,  # STATUS_FLAGS
            0x7D: 0,  # STATUS_MASK
        }
        # Map addr_reg -> data_reg for multiplexed TMC4671 register pairs
        self._mux_data_to_addr = {0x00: 0x01, 0x02: 0x03, 0x4D: 0x4E, 0x6C: 0x6D, 0x6E: 0x6F}

    def update_from_plant(
        self,
        *,
        target_pos_mm: float,
        actual_pos_mm: float,
        actual_vel_mm_s: float,
        iq_actual_a: float,
        id_actual_a: float = 0.0,
    ) -> None:
        """Refresh live TMC4671 encoder/position/velocity/torque registers from plant state."""
        counts_per_mm = TMC4671_COUNTS_PER_REV / max(self.rotation_distance_mm, 1e-6)
        pos_tgt = int(round(target_pos_mm * counts_per_mm)) & 0xFFFFFFFF
        pos_act = int(round(actual_pos_mm * counts_per_mm)) & 0xFFFFFFFF
        # Mechanical rpm, matching the host-table protocol.
        vel_act = int(round(actual_vel_mm_s * 60.0 / self.rotation_distance_mm)) & 0xFFFFFFFF
        iq_lsb = max(-32768, min(32767, int(round((iq_actual_a * 1000.0) / self.ma_per_lsb))))
        id_lsb = max(-32768, min(32767, int(round((id_actual_a * 1000.0) / self.ma_per_lsb))))
        tf_word = ((iq_lsb & 0xFFFF) << 16) | (id_lsb & 0xFFFF)

        # Preserve host-written target when in torque mode; update in position mode
        if (self.regs.get(0x63, 3) & 0xFF) == 3:
            self.regs[0x68] = pos_tgt
        self.regs[0x6B] = pos_act
        self.regs[0x6A] = vel_act
        self.regs[0x69] = tf_word
        self.regs[0x64] = tf_word
        self.regs[0x27] = int(round(actual_pos_mm * (4000.0 / max(self.rotation_distance_mm, 1e-6)))) % 4000

    def read_reg(self, reg: int) -> int:
        reg = int(reg) & 0x7F
        if (reg in (0x12, 0x69) and (self.regs[0x63] & 255) == 8
                and (self.regs.get(0x1A, 0) & 255) == 7):
            if not self.winding_connected:
                return 0
            # Steady-state magnitude for DC alignment or open-loop DDS.
            hz = (abs(self.regs.get(0x21, 0)) * 25000.0 / (1 << 32)
                  if self.regs.get(0x52) == 2 else 0.0)
            z = math.hypot(self.winding_resistance_ohm, math.tau * hz * self.winding_inductance_h)
            ud = ((self.regs.get(0x24, 0) + 32768) & 65535) - 32768
            amps = ud * self.v_bus_v / (32767 * z)
            return max(-32768, min(32767, int(amps * 1000 / self.ma_per_lsb))) & 65535
        if reg == 0x02:
            addr_idx = self.regs.get(0x03, 0)
            if addr_idx == 1:
                # ADC_AGPI_A_RAW_ADC_VM_RAW driven by DS_ANALOG_INPUT_STAGE_CFG (0x0C) CFG_ADC_VM [11:8]
                cfg_vm = (self.regs.get(0x0C, 0x400) >> 8) & 0xF
                if cfg_vm == 5:
                    vm_raw = 32768  # GND offset calibration
                elif cfg_vm == 3:
                    vm_raw = 32768 + 16384  # +1.25 V internal reference
                elif cfg_vm == 2:
                    vm_raw = 32768 - 16384  # low rail
                else:
                    pin_v = self.v_bus_v / max(self.voltage_scale_ratio, 1.0)
                    vm_raw = max(0, min(65535, int(round(32768 + (pin_v / 1.25) * 16384))))
                return ((32768 << 16) | (vm_raw & 0xFFFF)) & 0xFFFFFFFF
        if reg in self._mux_data_to_addr:
            addr_idx = self.regs.get(self._mux_data_to_addr[reg], 0)
            return self.subregs.get((reg, addr_idx), 0) & 0xFFFFFFFF
        return self.regs.get(reg, 0) & 0xFFFFFFFF

    def write_reg(self, reg: int, val: int) -> None:
        reg = int(reg) & 0x7F
        val &= 0xFFFFFFFF
        if reg in self._mux_data_to_addr:
            addr_idx = self.regs.get(self._mux_data_to_addr[reg], 0)
            self.subregs[(reg, addr_idx)] = val
        else:
            self.regs[reg] = val

    def handle_spi(self, tx_data: bytes) -> bytes:
        """Process 5-byte direct (non-pipelined) TMC4671 SPI frame."""
        if len(tx_data) < 5:
            return bytes(len(tx_data))
        cmd = tx_data[0]
        is_write = bool(cmd & 0x80)
        reg = cmd & 0x7F
        if is_write:
            val = (tx_data[1] << 24) | (tx_data[2] << 16) | (tx_data[3] << 8) | tx_data[4]
            self.write_reg(reg, val)
            return bytes((cmd, tx_data[1], tx_data[2], tx_data[3], tx_data[4]))
        val = self.read_reg(reg)
        return bytes(
            (
                cmd,
                (val >> 24) & 0xFF,
                (val >> 16) & 0xFF,
                (val >> 8) & 0xFF,
                val & 0xFF,
            )
        )


# ---------------------------------------------------------------------------
# Coupled Live Virtual Printer Plant
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class StepperChannelConfig:
    """Physical mapping for one stepper role (matched to MCU OID via ``step_pin``)."""

    role: str  # "stepper_x", "stepper_y", "stepper_z", "stepper_z1", ..., "extruder"
    step_pin: str
    step_distance_mm: float = 40.0 / (200.0 * 16.0)
    dir_invert: bool = False
    initial_pos_mm: float = 0.0
    min_pos_mm: float | None = None
    max_pos_mm: float | None = None
    mcu_name: str = "mcu"


class VirtualPrinterPlant:
    """Live incremental multiphysics printer plant driving all virtual peripherals.

    Integrates:
    - Stepper-to-axis kinematics (``corexy`` / ``cartesian``) and multi-Z corners.
    - Coupled 2-DOF Kelvin-Voigt belt + optional frame rocking oscillator with
      spatially-varying 3D FEA belt stiffness ``f(x, y)`` for live ADXL345 / LIS2DW.
    - Hotend (``melt_pde``) and heated-bed thermal ODEs for live thermistors.
    - ``bed_plate_fem`` warp + tilt + Z-compliance for live endstops, Tap, Beacon,
      BLTouch, and HX71x load-cell probe.
    - Live motor torque / ``SG_RESULT`` / encoder position for TMC2209 / TMC5160 /
      TMC4671.
    """

    def __init__(
        self,
        *,
        kinematics: str = "corexy",
        plant_params: PlantParams | None = None,
        bed_surface: BedSurfaceModel | None = None,
        hotend_thermal: HeaterThermalChannel | None = None,
        bed_thermal: HeaterThermalChannel | None = None,
        filament_diameter_mm: float = 1.75,
        seed: int = 42,
    ) -> None:
        self.kinematics = str(kinematics).lower()
        self.plant_params = plant_params or PlantParams(name="virtual_default")
        self.bed_surface = bed_surface or BedSurfaceModel(
            bed_x_mm=self.plant_params.x_max_mm,
            bed_y_mm=self.plant_params.y_max_mm,
        )
        self.hotend_thermal = hotend_thermal or HeaterThermalChannel(
            name="extruder",
            heater_power_w=80.0,
            heat_capacity_j_per_k=14.0,
            ambient_loss_w_per_k=0.14,
            sensor_responsiveness_1_per_s=0.35,
            use_melt_pde=True,
        )
        self.bed_thermal = bed_thermal or HeaterThermalChannel(
            name="heater_bed",
            heater_power_w=450.0,
            heat_capacity_j_per_k=320.0,
            ambient_loss_w_per_k=1.8,
            sensor_responsiveness_1_per_s=0.15,
            use_melt_pde=False,
        )
        self.filament_area_m2 = math.pi * ((float(filament_diameter_mm) * 0.5e-3) ** 2)
        self.rng = np.random.default_rng(int(seed))
        self._lock = threading.RLock()

        # Stepper channel configs indexed by canonical step_pin and role
        self.stepper_by_pin: dict[str, StepperChannelConfig] = {}
        self.stepper_by_role: dict[str, StepperChannelConfig] = {}
        self.stepper_pos_mm: dict[str, float] = {}
        self.stepper_vel_mm_s: dict[str, float] = {}
        self.stepper_steps: dict[str, int] = {}

        # Heater / fan / thermistor pin bindings
        self.heater_by_pin: dict[str, HeaterThermalChannel] = {}
        self.thermistor_by_pin: dict[str, HeaterThermalChannel] = {}
        self.part_fan_pins: set[str] = set()

        # Endstops, probes, BLTouch, load cell
        self.endstops_by_pin: dict[str, VirtualEndstopConfig] = {}
        self.bltouch_by_control_pin: dict[str, VirtualBLTouchState] = {}
        self.bltouch_by_sensor_pin: dict[str, VirtualBLTouchState] = {}
        self.load_cell: VirtualLoadCell | None = None

        # SPI & UART peripherals
        self.adxl_by_cs_pin: dict[str, VirtualADXL345] = {}
        self.lis2dw_by_cs_pin: dict[str, VirtualLIS2DW] = {}
        self.tmc2209_by_uart: dict[tuple[str, int], VirtualTMC2209] = {}
        self.tmc5160_by_cs_pin: dict[str, VirtualTMC5160] = {}
        self.tmc4671_by_cs_pin: dict[str, VirtualTMC4671] = {}
        self.stallguard_driver_by_diag_pin: dict[str, VirtualTMC2209 | VirtualTMC5160] = {}

        # Live kinematic & dynamic state (SI: meters, m/s, m/s^2)
        self.x_cmd_m: float = 0.0
        self.y_cmd_m: float = 0.0
        self.z_cmd_m: float = 0.0
        self.e_cmd_m: float = 0.0
        self.vx_cmd_m_s: float = 0.0
        self.vy_cmd_m_s: float = 0.0
        self.vz_cmd_m_s: float = 0.0
        self.ve_cmd_m_s: float = 0.0

        # Physical toolhead structural state (2-DOF Kelvin-Voigt belt + optional frame mode)
        self.x_load_m: float = 0.0
        self.y_load_m: float = 0.0
        self.vx_load_m_s: float = 0.0
        self.vy_load_m_s: float = 0.0
        self.ax_load_m_s2: float = 0.0
        self.ay_load_m_s2: float = 0.0
        self.az_load_m_s2: float = GRAVITY_M_S2
        self._x_frame_m: float = 0.0
        self._vx_frame_m_s: float = 0.0
        self._y_frame_m: float = 0.0
        self._vy_frame_m_s: float = 0.0
        self._ax_cmd_est_m_s2: float = 0.0
        self._ay_cmd_est_m_s2: float = 0.0
        self._prev_vx_cmd_m_s: float = 0.0
        self._prev_vy_cmd_m_s: float = 0.0
        self._prev_vz_cmd_m_s: float = 0.0

        # Physical hard-stop clamp tracking (for sensorless StallGuard)
        self.x_stalled: bool = False
        self.y_stalled: bool = False
        self.iq_x_a: float = 0.0
        self.iq_y_a: float = 0.0

        # Current simulation time [s]
        self.sim_time_s: float = 0.0
        self._last_thermal_time_s: float = 0.0

    @classmethod
    def from_printer_spec(
        cls,
        spec: Any,
        *,
        z_corner_offsets_mm: list[float] | None = None,
        seed: int = 42,
    ) -> "VirtualPrinterPlant":
        """Hydrate a complete closed-loop plant directly from a PrintSim ``PrinterSpec``."""
        pp = PlantParams.from_printer_spec(spec)
        bed = BedSurfaceModel.from_printer_spec(spec, z_corner_offsets_mm=z_corner_offsets_mm)
        arch = spec.architecture
        if arch == "delta":
            raise ValueError("Virtual MCU sessions do not support Delta kinematics")
        kin = "cartesian" if "cartesian" in arch else "corexy"
        heater_w = float(spec.toolhead.hotend.heater_power_w)
        hotend_geom = _default_hotend_geometry(heater_power_w=heater_w)
        hotend = HeaterThermalChannel(
            name="extruder",
            heater_power_w=heater_w,
            heat_capacity_j_per_k=16.0,
            ambient_loss_w_per_k=0.18,
            sensor_responsiveness_1_per_s=0.30,
            use_melt_pde=True,
            hotend_geom=hotend_geom,
        )
        bed_w = float(getattr(spec.bed, "heater_power_w", 450.0) or 450.0)
        bed_mass_kg = max(float(getattr(spec.bed, "mass_g", 1800.0) or 1800.0) * 1e-3, 0.2)
        bed_th = HeaterThermalChannel(
            name="heater_bed",
            heater_power_w=bed_w,
            heat_capacity_j_per_k=bed_mass_kg * 897.0 * 0.35,  # Al 6061 effective thermal mass
            ambient_loss_w_per_k=2.0,
            sensor_responsiveness_1_per_s=0.15,
            use_melt_pde=False,
        )
        return cls(
            kinematics=kin,
            plant_params=pp,
            bed_surface=bed,
            hotend_thermal=hotend,
            bed_thermal=bed_th,
            seed=seed,
        )

    # -- Peripheral registration helpers ------------------------------------

    @staticmethod
    def _scoped_pin(mcu_name: str, pin: str) -> str:
        return f"{str(mcu_name or 'mcu').upper()}:{str(pin).upper()}"

    def lookup_pin(self, table: dict[str, Any], mcu_name: str, pin: str | None) -> Any:
        if not pin:
            return None
        p = str(pin).upper()
        scoped = self._scoped_pin(mcu_name, p)
        if scoped in table:
            return table[scoped]
        return table.get(p)

    def register_stepper(self, cfg: StepperChannelConfig) -> None:
        with self._lock:
            pin = cfg.step_pin.upper()
            scoped = self._scoped_pin(cfg.mcu_name, pin)
            self.stepper_by_pin[scoped] = cfg
            if cfg.mcu_name.lower() == "mcu" or pin not in self.stepper_by_pin:
                self.stepper_by_pin[pin] = cfg
            self.stepper_by_role[cfg.role] = cfg
            self.stepper_pos_mm[cfg.role] = float(cfg.initial_pos_mm)
            self.stepper_vel_mm_s[cfg.role] = 0.0
            self.stepper_steps[cfg.role] = 0
            self._sync_kinematics_from_steppers(dt_s=0.0, snap_load=True)

    def register_heater(
        self,
        heater_pin: str,
        thermistor_pin: str,
        channel: HeaterThermalChannel,
    ) -> None:
        self.heater_by_pin[heater_pin.upper()] = channel
        self.thermistor_by_pin[thermistor_pin.upper()] = channel

    def register_part_fan(self, pin: str) -> None:
        self.part_fan_pins.add(pin.upper())

    def register_endstop(self, cfg: VirtualEndstopConfig) -> None:
        with self._lock:
            pin = cfg.pin.upper()
            scoped = self._scoped_pin(cfg.mcu_name, pin)
            self.endstops_by_pin[scoped] = cfg
            if cfg.mcu_name.lower() == "mcu" or pin not in self.endstops_by_pin:
                self.endstops_by_pin[pin] = cfg
            if cfg.kind == "probe_bltouch":
                state = VirtualBLTouchState()
                self.bltouch_by_sensor_pin[scoped] = state
                self.bltouch_by_sensor_pin[pin] = state
                if cfg.bltouch_control_pin:
                    self.bltouch_by_control_pin[cfg.bltouch_control_pin.upper()] = state

    def register_adxl345(self, dev: VirtualADXL345) -> None:
        self.adxl_by_cs_pin[dev.cs_pin.upper()] = dev

    def register_lis2dw(self, dev: VirtualLIS2DW) -> None:
        self.lis2dw_by_cs_pin[dev.cs_pin.upper()] = dev

    def register_tmc2209(self, drv: VirtualTMC2209) -> None:
        self.tmc2209_by_uart[(drv.uart_pin.upper(), drv.uart_address)] = drv
        if drv.diag_pin:
            self.stallguard_driver_by_diag_pin[drv.diag_pin.upper()] = drv

    def register_tmc5160(self, drv: VirtualTMC5160) -> None:
        self.tmc5160_by_cs_pin[drv.cs_pin.upper()] = drv
        if drv.diag_pin:
            self.stallguard_driver_by_diag_pin[drv.diag_pin.upper()] = drv

    def register_tmc4671(self, drv: VirtualTMC4671) -> None:
        with self._lock:
            pin = drv.cs_pin.upper()
            scoped = self._scoped_pin(drv.mcu_name, pin)
            self.tmc4671_by_cs_pin[scoped] = drv
            if drv.mcu_name.lower() == "mcu" or pin not in self.tmc4671_by_cs_pin:
                self.tmc4671_by_cs_pin[pin] = drv

    def register_load_cell(self, lc: VirtualLoadCell) -> None:
        self.load_cell = lc

    # -- Live state updates --------------------------------------------------

    def set_pwm_duty(self, pin: str, duty: float, pulse_width_s: float = 0.0) -> None:
        """Apply updated PWM/digital-out duty from MCU to heaters, fans, or BLTouch."""
        p = pin.upper()
        if p in self.heater_by_pin:
            self.heater_by_pin[p].pwm_duty = max(0.0, min(1.0, float(duty)))
        if p in self.part_fan_pins:
            self.hotend_thermal.fan_duty = max(0.0, min(1.0, float(duty)))
        if p in self.bltouch_by_control_pin and pulse_width_s > 0.0:
            self.bltouch_by_control_pin[p].handle_pwm_pulse_s(pulse_width_s)

    def get_z_stepper_positions_mm(self) -> list[float]:
        """Return ordered Z stepper positions [mm]: [stepper_z, stepper_z1, stepper_z2, stepper_z3]."""
        roles = ("stepper_z", "stepper_z1", "stepper_z2", "stepper_z3")
        vals = [self.stepper_pos_mm[r] for r in roles if r in self.stepper_pos_mm]
        if not vals:
            return [self.z_cmd_m * 1e3]
        return vals

    def update_stepper_steps(self, role: str, mcu_steps: int, dt_s: float) -> None:
        """Update one stepper's raw MCU step count and compute its physical position [mm]."""
        with self._lock:
            cfg = self.stepper_by_role.get(role)
            if cfg is None:
                return
            self.stepper_steps[role] = int(mcu_steps)
            sign = -1.0 if cfg.dir_invert else 1.0
            new_pos_mm = cfg.initial_pos_mm + sign * float(mcu_steps) * cfg.step_distance_mm
            old_pos_mm = self.stepper_pos_mm.get(role, new_pos_mm)
            self.stepper_pos_mm[role] = new_pos_mm
            if dt_s > 1e-9:
                self.stepper_vel_mm_s[role] = (new_pos_mm - old_pos_mm) / dt_s

    def refresh_kinematics(self, dt_s: float = 0.0) -> None:
        """Refresh Cartesian toolhead kinematics from current stepper positions (thread-safe)."""
        with self._lock:
            self._sync_kinematics_from_steppers(dt_s=dt_s, snap_load=False)

    def _sync_kinematics_from_steppers(self, dt_s: float, snap_load: bool = False) -> None:
        """Compute Cartesian toolhead targets (x, y, z, e) from individual stepper positions."""
        a_mm = self.stepper_pos_mm.get("stepper_x", 0.0)
        b_mm = self.stepper_pos_mm.get("stepper_y", 0.0)
        if "corexy" in self.kinematics:
            x_mm = 0.5 * (a_mm + b_mm)
            y_mm = 0.5 * (a_mm - b_mm)
        else:
            x_mm = a_mm
            y_mm = b_mm
        z_vals = self.get_z_stepper_positions_mm()
        z_mm = sum(z_vals) / float(len(z_vals))
        e_mm = self.stepper_pos_mm.get("extruder", 0.0)

        new_x_m = x_mm * 1e-3
        new_y_m = y_mm * 1e-3
        new_z_m = z_mm * 1e-3
        new_e_m = e_mm * 1e-3

        if dt_s > 1e-9:
            dx_m = new_x_m - self.x_cmd_m
            dy_m = new_y_m - self.y_cmd_m
            vx = dx_m / dt_s
            vy = dy_m / dt_s
            vz = (new_z_m - self.z_cmd_m) / dt_s
            ve = (new_e_m - self.e_cmd_m) / dt_s
            # Check physical hard-stop stall (when moving against min/max travel stop).
            # Between individual microsteps (e.g. 15 us endstop debounce samples), dx_m
            # is zero even while the motor is driving continuously into the hard stop;
            # hold the active stall latch for up to 20 ms between steps and release
            # immediately if motion reverses away from the stop.
            x_cfg = self.stepper_by_role.get("stepper_x")
            y_cfg = self.stepper_by_role.get("stepper_y")
            x_min = x_cfg.min_pos_mm if (x_cfg and x_cfg.min_pos_mm is not None) else self.plant_params.x_min_mm
            x_max = x_cfg.max_pos_mm if (x_cfg and x_cfg.max_pos_mm is not None) else self.plant_params.x_max_mm
            y_min = y_cfg.min_pos_mm if (y_cfg and y_cfg.min_pos_mm is not None) else self.plant_params.y_min_mm
            y_max = y_cfg.max_pos_mm if (y_cfg and y_cfg.max_pos_mm is not None) else self.plant_params.y_max_mm
            if abs(dx_m) > 0.0:
                self.x_stalled = bool((x_mm <= x_min and vx < -1e-4) or (x_mm >= x_max and vx > 1e-4))
                self._x_stall_hold_s = 0.020 if self.x_stalled else 0.0
            elif self.x_stalled:
                self._x_stall_hold_s = max(0.0, getattr(self, "_x_stall_hold_s", 0.0) - dt_s)
                if self._x_stall_hold_s <= 0.0 or (x_min < x_mm < x_max):
                    self.x_stalled = False
            if abs(dy_m) > 0.0:
                self.y_stalled = bool((y_mm <= y_min and vy < -1e-4) or (y_mm >= y_max and vy > 1e-4))
                self._y_stall_hold_s = 0.020 if self.y_stalled else 0.0
            elif self.y_stalled:
                self._y_stall_hold_s = max(0.0, getattr(self, "_y_stall_hold_s", 0.0) - dt_s)
                if self._y_stall_hold_s <= 0.0 or (y_min < y_mm < y_max):
                    self.y_stalled = False

            self._ax_cmd_est_m_s2 = (vx - self._prev_vx_cmd_m_s) / dt_s
            self._ay_cmd_est_m_s2 = (vy - self._prev_vy_cmd_m_s) / dt_s
            self._prev_vx_cmd_m_s = vx
            self._prev_vy_cmd_m_s = vy
            self._prev_vz_cmd_m_s = vz
            self.vx_cmd_m_s = vx
            self.vy_cmd_m_s = vy
            self.vz_cmd_m_s = vz
            self.ve_cmd_m_s = ve
        else:
            self.x_stalled = False
            self.y_stalled = False

        self.x_cmd_m = new_x_m
        self.y_cmd_m = new_y_m
        self.z_cmd_m = new_z_m
        self.e_cmd_m = new_e_m
        self.hotend_thermal.volumetric_flow_m3_s = max(0.0, self.ve_cmd_m_s) * self.filament_area_m2

        if snap_load:
            self.x_load_m = new_x_m
            self.y_load_m = new_y_m
            self.vx_load_m_s = 0.0
            self.vy_load_m_s = 0.0
            self.ax_load_m_s2 = 0.0
            self.ay_load_m_s2 = 0.0

    def step_physics(self, dt_s: float) -> None:
        """Advance coupled structural oscillator, thermal ODEs, and TMC state by ``dt_s``."""
        if dt_s <= 0.0:
            return
        with self._lock:
            self._step_physics_locked(dt_s)

    def _step_physics_locked(self, dt_s: float) -> None:
        self.sim_time_s += dt_s
        self._sync_kinematics_from_steppers(dt_s=dt_s, snap_load=False)

        pp = self.plant_params
        x_mm = self.x_cmd_m * 1e3
        y_mm = self.y_cmd_m * 1e3
        fx_hz = max(pp.sample_spatial_freq_hz(x_mm, y_mm, "x"), 5.0)
        fy_hz = max(pp.sample_spatial_freq_hz(x_mm, y_mm, "y"), 5.0)
        wx = 2.0 * math.pi * fx_hz
        wy = 2.0 * math.pi * fy_hz
        cx = 2.0 * pp.zeta_x * wx
        cy = 2.0 * pp.zeta_y * wy

        # Sub-step structural oscillator at <= 100 us for exact resonance frequency & damping
        max_struct_dt = 1.0e-4
        n_sub = max(1, int(math.ceil(dt_s / max_struct_dt)))
        h = dt_s / n_sub
        use_frame = pp.frame_mode_freq_hz > 5.0 and (pp.frame_mode_share_x > 0.0 or pp.frame_mode_share_y > 0.0)
        wf = 2.0 * math.pi * pp.frame_mode_freq_hz if use_frame else 0.0
        cf = 2.0 * pp.frame_mode_damping * wf if use_frame else 0.0

        ax_tot = 0.0
        ay_tot = 0.0
        for _ in range(n_sub):
            # Kelvin-Voigt belt spring + damper connecting motor target to toolhead mass
            ax_belt = (wx * wx) * (self.x_cmd_m - self.x_load_m) + cx * (self.vx_cmd_m_s - self.vx_load_m_s)
            ay_belt = (wy * wy) * (self.y_cmd_m - self.y_load_m) + cy * (self.vy_cmd_m_s - self.vy_load_m_s)
            # Semi-implicit symplectic Euler (zero artificial numerical damping)
            self.vx_load_m_s += ax_belt * h
            self.x_load_m += self.vx_load_m_s * h
            self.vy_load_m_s += ay_belt * h
            self.y_load_m += self.vy_load_m_s * h
            ax_tot = ax_belt
            ay_tot = ay_belt

            if use_frame:
                ax_f = -(wf * wf) * self._x_frame_m - cf * self._vx_frame_m_s - pp.frame_mode_share_x * ax_belt
                ay_f = -(wf * wf) * self._y_frame_m - cf * self._vy_frame_m_s - pp.frame_mode_share_y * ay_belt
                self._vx_frame_m_s += ax_f * h
                self._x_frame_m += self._vx_frame_m_s * h
                self._vy_frame_m_s += ay_f * h
                self._y_frame_m += self._vy_frame_m_s * h
                ax_tot += ax_f
                ay_tot += ay_f

        # CoreXY off-diagonal cross-coupling
        cross = pp.corexy_cross_coupling_gain
        self.ax_load_m_s2 = ax_tot + cross * ay_tot
        self.ay_load_m_s2 = ay_tot + cross * ax_tot
        self.az_load_m_s2 = GRAVITY_M_S2

        # Compute live motor FOC currents (I_q) and refresh virtual TMC drivers
        f_belt_x = pp.m_x_kg * ax_tot
        f_belt_y = pp.m_y_kg * ay_tot
        tau_x = f_belt_x * pp.pulley_radius_m + (0.45 if self.x_stalled else 0.0)
        tau_y = f_belt_y * pp.pulley_radius_m + (0.45 if self.y_stalled else 0.0)
        kt = max(pp.kt_peak_nm_per_a * max(pp.motors_per_belt, 1), 0.05)
        self.iq_x_a = max(-pp.i_peak_max_a, min(pp.i_peak_max_a, tau_x / kt))
        self.iq_y_a = max(-pp.i_peak_max_a, min(pp.i_peak_max_a, tau_y / kt))

        load_x = min(1.0, abs(self.iq_x_a) / max(pp.i_peak_max_a, 0.5))
        load_y = min(1.0, abs(self.iq_y_a) / max(pp.i_peak_max_a, 0.5))
        for drv in self.tmc2209_by_uart.values():
            is_y = drv.axis == "y"
            drv.update_from_plant(
                velocity_mm_s=(self.vy_cmd_m_s if is_y else self.vx_cmd_m_s) * 1e3,
                load_fraction=load_y if is_y else load_x,
                stalled=self.y_stalled if is_y else self.x_stalled,
                microstep_pos=self.stepper_steps.get("stepper_y" if is_y else "stepper_x", 0),
            )
        for drv in self.tmc5160_by_cs_pin.values():
            is_y = drv.axis == "y"
            drv.update_from_plant(
                velocity_mm_s=(self.vy_cmd_m_s if is_y else self.vx_cmd_m_s) * 1e3,
                load_fraction=load_y if is_y else load_x,
                stalled=self.y_stalled if is_y else self.x_stalled,
                microstep_pos=self.stepper_steps.get("stepper_y" if is_y else "stepper_x", 0),
            )
        seen_tmc4671: set[int] = set()
        is_corexy = "corexy" in self.kinematics
        for drv in self.tmc4671_by_cs_pin.values():
            did = id(drv)
            if did in seen_tmc4671:
                continue
            seen_tmc4671.add(did)
            is_y = drv.axis == "y"
            if is_corexy:
                # CoreXY: Loop A (stepper_x / x1) = X + Y; Loop B (stepper_y / y1) = X - Y
                tgt_mm = (self.x_cmd_m - self.y_cmd_m if is_y else self.x_cmd_m + self.y_cmd_m) * 1e3
                act_mm = (self.x_load_m - self.y_load_m if is_y else self.x_load_m + self.y_load_m) * 1e3
                vel_mm_s = (
                    self.vx_load_m_s - self.vy_load_m_s if is_y else self.vx_load_m_s + self.vy_load_m_s
                ) * 1e3
                iq_a = 0.5 * (self.iq_x_a - self.iq_y_a) if is_y else 0.5 * (self.iq_x_a + self.iq_y_a)
            else:
                tgt_mm = (self.y_cmd_m if is_y else self.x_cmd_m) * 1e3
                act_mm = (self.y_load_m if is_y else self.x_load_m) * 1e3
                vel_mm_s = (self.vy_load_m_s if is_y else self.vx_load_m_s) * 1e3
                iq_a = self.iq_y_a if is_y else self.iq_x_a
            drv.update_from_plant(
                target_pos_mm=tgt_mm,
                actual_pos_mm=act_mm,
                actual_vel_mm_s=vel_mm_s,
                iq_actual_a=iq_a,
            )

        # Advance thermal ODEs at >= 5 ms granularity (avoid redundant tiny calls)
        dt_th = self.sim_time_s - self._last_thermal_time_s
        if dt_th >= 0.005:
            self._last_thermal_time_s = self.sim_time_s
            seen: set[int] = set()
            for ch in (self.hotend_thermal, self.bed_thermal, *self.heater_by_pin.values()):
                cid = id(ch)
                if cid not in seen:
                    seen.add(cid)
                    ch.step(dt_th)

    def force_step_thermal(self) -> None:
        """Flush any pending thermal integration up to ``sim_time_s``."""
        dt_th = self.sim_time_s - self._last_thermal_time_s
        if dt_th > 1e-6:
            self._last_thermal_time_s = self.sim_time_s
            seen: set[int] = set()
            for ch in (self.hotend_thermal, self.bed_thermal, *self.heater_by_pin.values()):
                cid = id(ch)
                if cid not in seen:
                    seen.add(cid)
                    ch.step(dt_th)

    # -- Sensor readouts -----------------------------------------------------

    def sample_accelerometer_mm_s2(self, noise_rms: float = 0.0) -> tuple[float, float, float]:
        """Return live toolhead acceleration ``(ax, ay, az)`` in mm/s^2."""
        ax = self.ax_load_m_s2 * 1e3
        ay = self.ay_load_m_s2 * 1e3
        az = self.az_load_m_s2 * 1e3
        if noise_rms > 0.0:
            n = self.rng.normal(0.0, noise_rms, size=3)
            ax += float(n[0])
            ay += float(n[1])
            az += float(n[2])
        return ax, ay, az

    def current_contact_force_n(self, probe_z_offset_mm: float = 0.0) -> float:
        """Compute downward nozzle-to-bed elastic contact force [N] for load-cell probing."""
        x_mm = self.x_cmd_m * 1e3
        y_mm = self.y_cmd_m * 1e3
        z_mm = self.z_cmd_m * 1e3
        z_surf = self.bed_surface.surface_z_mm(
            x_mm,
            y_mm,
            self.get_z_stepper_positions_mm(),
            bed_temp_c=self.bed_thermal.block_temp_c,
        ) + probe_z_offset_mm
        penetration_mm = z_surf - z_mm
        if penetration_mm <= 0.0:
            return 0.0
        return penetration_mm * max(self.bed_surface.z_stiffness_n_per_mm, 1.0)

    def read_endstop_pin_value(self, pin: str, *, mcu_name: str = "mcu") -> int:
        """Evaluate live digital state (0 or 1) of a registered endstop or probe pin."""
        with self._lock:
            return self._read_endstop_pin_value_locked(pin, mcu_name=mcu_name)

    def _read_endstop_pin_value_locked(self, pin: str, *, mcu_name: str = "mcu") -> int:
        p = pin.upper()
        cfg = self.lookup_pin(self.endstops_by_pin, mcu_name, p)
        if cfg is None:
            # Check if bound directly to a TMC StallGuard DIAG pin
            drv = self.stallguard_driver_by_diag_pin.get(p)
            if drv is not None:
                return 1 if drv.stall_triggered else 0
            return 0

        x_mm = self.x_cmd_m * 1e3
        y_mm = self.y_cmd_m * 1e3
        z_mm = self.z_cmd_m * 1e3
        triggered = False

        if cfg.kind == "axis_min":
            pos = {"x": x_mm, "y": y_mm, "z": z_mm}.get(cfg.axis.lower(), 0.0)
            triggered = pos <= cfg.trigger_pos_mm + 1e-6
        elif cfg.kind == "axis_max":
            pos = {"x": x_mm, "y": y_mm, "z": z_mm}.get(cfg.axis.lower(), 0.0)
            triggered = pos >= cfg.trigger_pos_mm - 1e-6
        elif cfg.kind == "stallguard":
            drv_pin = (cfg.stallguard_driver_pin or p).upper()
            drv = self.stallguard_driver_by_diag_pin.get(drv_pin)
            if drv is not None:
                triggered = drv.stall_triggered
            else:
                triggered = self.y_stalled if cfg.axis.lower() == "y" else self.x_stalled
        elif cfg.kind in ("probe_tap", "probe_beacon", "probe_bltouch"):
            px = x_mm + cfg.probe_offset_x_mm
            py = y_mm + cfg.probe_offset_y_mm
            z_surf = self.bed_surface.surface_z_mm(
                px,
                py,
                self.get_z_stepper_positions_mm(),
                bed_temp_c=self.bed_thermal.block_temp_c,
            )
            compliance_mm = (
                self.bed_surface.tap_compliance_mm(px, py, force_n=cfg.tap_force_n)
                if cfg.kind == "probe_tap"
                else 0.0
            )
            jitter_mm = (
                float(self.rng.normal(0.0, cfg.repeatability_um * 1e-3))
                if cfg.repeatability_um > 0.0
                else 0.0
            )
            # Downward bed compliance means nozzle must descend slightly further (-compliance_mm)
            trigger_z = z_surf + cfg.probe_z_offset_mm - compliance_mm + jitter_mm
            if cfg.kind == "probe_bltouch":
                blt = self.bltouch_by_sensor_pin.get(p)
                if blt is None or not blt.pin_down:
                    triggered = False
                else:
                    if z_mm <= trigger_z + 1e-6:
                        blt.triggered = True
                    triggered = blt.triggered
            else:
                triggered = z_mm <= trigger_z + 1e-6

        raw_val = 1 if triggered else 0
        return (1 - raw_val) if cfg.invert_pin else raw_val

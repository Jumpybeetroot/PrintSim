"""Real Kalico `kin_extruder.c` (C PA engine) & `control_mpc.py` (MPC heater) SIL bridge.

Compiles Kalico's production ``klippy/chelper/kin_extruder.c`` alongside
``integrate.c``, ``trapq.c``, and ``kin_shaper.c`` into a SHA-256 cached shared
library under ``.cache/sil/`` so linear, ``tanh``, and ``recipr`` nonlinear
pressure advance execute through Kalico's exact C math.

Also loads Kalico's real ``klippy/extras/control_mpc.py`` (``ControlMPC``) and
runs it in closed-loop co-simulation against a physical hotend thermal plant
driven by the C-level extrusion flow profile, comparing real ``ControlMPC``
against a reactive PID baseline.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import importlib.util
import math
import pathlib
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np


_EXTRUDER_C_SOURCES = ("integrate.c", "trapq.c", "kin_shaper.c", "kin_extruder.c")
_EXTRUDER_HEADERS = (
    "integrate.h",
    "trapq.h",
    "kin_shaper.h",
    "itersolve.h",
    "list.h",
    "compiler.h",
    "pyhelper.h",
)

# Kalico's standard parabolic PA velocity smoother on [-0.5, 0.5]:
# w(u) = 1.5 - 6.0 * u^2, integral_{-0.5}^{0.5} w(u) du = 1.0
_PA_PARABOLIC_SMOOTHER: tuple[float, ...] = (1.5, 0.0, -6.0)

_EXTRUDER_HARNESS_C = r"""
#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "compiler.h"
#include "integrate.h"
#include "itersolve.h"
#include "kin_shaper.h"
#include "trapq.h"

/* Stub for pyhelper.h errorf used by kin_extruder.c */
void errorf(const char *fmt, ...) {
    (void)fmt;
}

struct pressure_advance_params;
typedef double (*pressure_advance_func)(
        double, double, struct pressure_advance_params *pa_params);

/* Exported symbols from kin_extruder.c */
struct stepper_kinematics *extruder_stepper_alloc(void);
void extruder_stepper_free(struct stepper_kinematics *sk);
void extruder_set_pressure_advance(struct stepper_kinematics *sk, double print_time,
                                   int n_params, double params[],
                                   pressure_advance_func func, double time_offset);
int extruder_set_smoothing_params(struct stepper_kinematics *sk, char axis,
                                  int n, double a[], double t_sm, double t_offs);
double pressure_advance_linear_model_func(double position, double pa_velocity,
                                          struct pressure_advance_params *pa_params);
double pressure_advance_tanh_model_func(double position, double pa_velocity,
                                        struct pressure_advance_params *pa_params);
double pressure_advance_recipr_model_func(double position, double pa_velocity,
                                          struct pressure_advance_params *pa_params);

static void
sil_ext_prepare_sentinels(struct trapq *tq, double t_min, double t_max, double pad_s)
{
    trapq_check_sentinels(tq);
    struct move *head = list_first_entry(&tq->moves, struct move, node);
    struct move *tail = list_last_entry(&tq->moves, struct move, node);
    struct move *first = list_next_entry(head, node);
    if (first == tail)
        return;

    struct move *last = list_prev_entry(tail, node);

    double pre_pad = 1000.0 + pad_s;
    if (t_min < first->print_time)
        pre_pad += (first->print_time - t_min);
    head->start_pos = first->start_pos;
    head->axes_r.x = 0.0;
    head->axes_r.y = 0.0;
    head->axes_r.z = 0.0;
    head->start_v = 0.0;
    head->half_accel = 0.0;
    head->print_time = first->print_time - pre_pad;
    head->move_t = pre_pad;

    double last_end_t = last->print_time + last->move_t;
    double last_dist = move_get_distance(last, last->move_t);
    double post_pad = 1000.0 + pad_s;
    if (t_max > last_end_t)
        post_pad += (t_max - last_end_t);
    tail->start_pos.x = last->start_pos.x + last->axes_r.x * last_dist;
    tail->start_pos.y = last->start_pos.y + last->axes_r.y * last_dist;
    tail->start_pos.z = last->start_pos.z + last->axes_r.z * last_dist;
    tail->axes_r.x = 0.0;
    tail->axes_r.y = 0.0;
    tail->axes_r.z = 0.0;
    tail->start_v = 0.0;
    tail->half_accel = 0.0;
    tail->print_time = last_end_t;
    tail->move_t = post_pad;
}

/* Evaluate an extruder trapq through Kalico's real kin_extruder.c.
 *
 * model_id:
 *   0 -> pressure_advance_linear_model_func (n_params=1: [pressure_advance])
 *   1 -> pressure_advance_tanh_model_func   (n_params=3: [linear_adv, nl_offset, lin_vel])
 *   2 -> pressure_advance_recipr_model_func (n_params=3: [linear_adv, nl_offset, lin_vel])
 */
int
sil_eval_extruder_moves(int n_moves,
                        const double *print_time,
                        const double *move_t,
                        const double *start_e,
                        const double *axis_r,
                        const double *start_v,
                        const double *half_accel,
                        int model_id,
                        int n_params,
                        const double *pa_params,
                        double smooth_time,
                        double time_offset,
                        int n_sm_coeffs,
                        const double *sm_coeffs,
                        int n_t,
                        const double *t_grid,
                        double *out_e_pos)
{
    if (n_t <= 0)
        return 0;
    if (n_moves <= 0) {
        for (int i = 0; i < n_t; ++i)
            out_e_pos[i] = 0.0;
        return 0;
    }

    struct trapq *tq = trapq_alloc();
    if (!tq)
        return -1;

    for (int i = 0; i < n_moves; ++i) {
        if (move_t[i] <= 0.0)
            continue;
        struct move *m = move_alloc();
        if (!m) {
            trapq_free(tq);
            return -1;
        }
        m->print_time = print_time[i];
        m->move_t = move_t[i];
        m->start_pos.x = start_e[i];
        m->start_pos.y = 0.0;
        m->start_pos.z = 0.0;
        m->axes_r.x = axis_r[i];
        m->axes_r.y = 0.0;
        m->axes_r.z = 0.0;
        m->start_v = start_v[i];
        m->half_accel = half_accel[i];
        trapq_add_move(tq, m);
    }

    double t_min = t_grid[0], t_max = t_grid[0];
    for (int i = 1; i < n_t; ++i) {
        if (t_grid[i] < t_min) t_min = t_grid[i];
        if (t_grid[i] > t_max) t_max = t_grid[i];
    }
    sil_ext_prepare_sentinels(tq, t_min, t_max, 2.0 * smooth_time + fabs(time_offset) + 1.0);

    struct stepper_kinematics *sk = extruder_stepper_alloc();
    if (!sk) {
        trapq_free(tq);
        return -1;
    }

    if (smooth_time > 0.0 && n_sm_coeffs > 0) {
        double sm_buf[16];
        int nc = n_sm_coeffs > 16 ? 16 : n_sm_coeffs;
        for (int i = 0; i < nc; ++i)
            sm_buf[i] = sm_coeffs[i];
        if (extruder_set_smoothing_params(sk, 'x', nc, sm_buf, smooth_time, 0.0) != 0) {
            extruder_stepper_free(sk);
            trapq_free(tq);
            return -2;
        }
    }

    pressure_advance_func fn = pressure_advance_linear_model_func;
    if (model_id == 1)
        fn = pressure_advance_tanh_model_func;
    else if (model_id == 2)
        fn = pressure_advance_recipr_model_func;

    double p_buf[3] = {0.0, 0.0, 0.0};
    int np = n_params > 3 ? 3 : (n_params < 0 ? 0 : n_params);
    for (int i = 0; i < np; ++i)
        p_buf[i] = pa_params[i];

    /* Activate PA well before t_min so pa_model_integrate uses it cleanly */
    extruder_set_pressure_advance(sk, t_min - 10.0, np, p_buf, fn, time_offset);

    struct move *head = list_first_entry(&tq->moves, struct move, node);
    struct move *tail = list_last_entry(&tq->moves, struct move, node);
    struct move *cur = list_next_entry(head, node);

    for (int i = 0; i < n_t; ++i) {
        double t = t_grid[i];
        while (cur != tail && t >= cur->print_time + cur->move_t)
            cur = list_next_entry(cur, node);
        while (cur != head && t < cur->print_time)
            cur = list_prev_entry(cur, node);
        double mt = t - cur->print_time;
        out_e_pos[i] = sk->calc_position_cb(sk, cur, mt);
    }

    extruder_stepper_free(sk);
    trapq_free(tq);
    return 0;
}
"""


def _resolve_chelper_dir(kalico_repo: str | pathlib.Path) -> pathlib.Path:
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    if (root / "kin_extruder.c").is_file() and (root / "trapq.c").is_file():
        return root
    chelper = root / "klippy" / "chelper"
    if (chelper / "kin_extruder.c").is_file() and (chelper / "trapq.c").is_file():
        return chelper
    raise FileNotFoundError(
        f"Kalico chelper kin_extruder.c not found under {root}"
    )


def is_kalico_extruder_available(kalico_repo: str | pathlib.Path) -> bool:
    """Return True if Kalico's kin_extruder.c, control_mpc.py, and gcc are available."""
    if shutil.which("gcc") is None:
        return False
    try:
        chelper = _resolve_chelper_dir(kalico_repo)
        root = pathlib.Path(kalico_repo).expanduser().resolve()
        has_c = all((chelper / name).is_file() for name in _EXTRUDER_C_SOURCES)
        has_mpc = (root / "klippy" / "extras" / "control_mpc.py").is_file()
        return has_c and has_mpc
    except (OSError, FileNotFoundError):
        return False


class CompiledKalicoExtruder:
    """Compiled ctypes wrapper around Kalico's real `klippy/chelper/kin_extruder.c`."""

    def __init__(self, kalico_repo: str | pathlib.Path) -> None:
        self.chelper_dir = _resolve_chelper_dir(kalico_repo)
        self.lib_path = self._compile_or_load()
        self.lib = ctypes.CDLL(str(self.lib_path))
        self.lib.sil_eval_extruder_moves.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self.lib.sil_eval_extruder_moves.restype = ctypes.c_int

    def _compile_or_load(self) -> pathlib.Path:
        hasher = hashlib.sha256()
        hasher.update(_EXTRUDER_HARNESS_C.encode("utf-8"))
        for fname in (*_EXTRUDER_C_SOURCES, *_EXTRUDER_HEADERS):
            p = self.chelper_dir / fname
            if p.is_file():
                hasher.update(fname.encode("utf-8"))
                hasher.update(p.read_bytes())
        digest = hasher.hexdigest()[:16]

        cache_dir = pathlib.Path(__file__).resolve().parents[3] / ".cache" / "sil"
        cache_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dylib" if sys.platform == "darwin" else ".so"
        out_lib = cache_dir / f"libkalico_extruder_{digest}{ext}"
        if out_lib.is_file():
            return out_lib

        gcc = shutil.which("gcc")
        if gcc is None:
            raise RuntimeError("gcc not found in PATH")

        with tempfile.TemporaryDirectory(prefix="printsim_ext_c_") as tmp:
            tmp_dir = pathlib.Path(tmp)
            harness_c = tmp_dir / "sil_extruder_harness.c"
            harness_c.write_text(_EXTRUDER_HARNESS_C, encoding="utf-8")
            sources = [str(self.chelper_dir / s) for s in _EXTRUDER_C_SOURCES] + [
                str(harness_c)
            ]
            tmp_lib = tmp_dir / f"libkalico_extruder{ext}"
            shared_flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            cmd = [
                gcc,
                "-O2",
                "-fPIC",
                shared_flag,
                f"-I{self.chelper_dir}",
                *sources,
                "-lm",
                "-o",
                str(tmp_lib),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to compile Kalico kin_extruder.c:\n{proc.stderr}"
                )
            shutil.copy2(tmp_lib, out_lib)
        return out_lib

    def eval_moves(
        self,
        *,
        print_time_s: Sequence[float],
        move_t_s: Sequence[float],
        start_e_mm: Sequence[float],
        axis_r: Sequence[float],
        start_v_mm_s: Sequence[float],
        half_accel_mm_s2: Sequence[float],
        t_grid_s: np.ndarray,
        model: str = "recipr",
        pa_params: Sequence[float] = (0.08, 0.14, 3.0),
        smooth_time_s: float = 0.020,
        time_offset_s: float = 0.0,
    ) -> np.ndarray:
        """Evaluate extruder position `e_pos_mm(t)` through Kalico's real `kin_extruder.c`."""
        model_map = {"linear": 0, "tanh": 1, "recipr": 2}
        if model not in model_map:
            raise ValueError(f"Unsupported PA model '{model}' (expected linear|tanh|recipr)")

        pt_arr = np.ascontiguousarray(print_time_s, dtype=np.float64)
        mt_arr = np.ascontiguousarray(move_t_s, dtype=np.float64)
        se_arr = np.ascontiguousarray(start_e_mm, dtype=np.float64)
        ar_arr = np.ascontiguousarray(axis_r, dtype=np.float64)
        sv_arr = np.ascontiguousarray(start_v_mm_s, dtype=np.float64)
        ha_arr = np.ascontiguousarray(half_accel_mm_s2, dtype=np.float64)
        pp_arr = np.ascontiguousarray(pa_params, dtype=np.float64)
        sm_arr = np.ascontiguousarray(_PA_PARABOLIC_SMOOTHER, dtype=np.float64)
        tg_arr = np.ascontiguousarray(t_grid_s, dtype=np.float64)
        out_arr = np.zeros_like(tg_arr, dtype=np.float64)

        rc = self.lib.sil_eval_extruder_moves(
            len(pt_arr),
            pt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            se_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ar_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sv_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ha_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            model_map[model],
            len(pp_arr),
            pp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(smooth_time_s),
            float(time_offset_s),
            len(sm_arr),
            sm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            len(tg_arr),
            tg_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if rc != 0:
            raise RuntimeError(f"sil_eval_extruder_moves failed with rc={rc}")
        return out_arr


# ---------------------------------------------------------------------------
# Real Kalico ControlMPC (`klippy/extras/control_mpc.py`) Closed-Loop SIL
# ---------------------------------------------------------------------------


class _MockReactor:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


class _MockFan:
    def __init__(self, t_grid_s: np.ndarray, speed_arr: np.ndarray) -> None:
        self._t = t_grid_s
        self._s = speed_arr

    def get_status(self, eventtime: float) -> dict[str, float]:
        return {"speed": float(np.interp(eventtime, self._t, self._s))}


class _MockExtruder:
    def __init__(self, heater: Any, t_grid_s: np.ndarray, e_pos_mm: np.ndarray) -> None:
        self._heater = heater
        self._t = t_grid_s
        self._e = e_pos_mm

    def get_heater(self) -> Any:
        return self._heater

    def find_past_position(self, print_time: float) -> float:
        return float(np.interp(print_time, self._t, self._e))


class _MockToolhead:
    def __init__(self, extruder: _MockExtruder) -> None:
        self._extruder = extruder

    def get_extruder(self) -> _MockExtruder:
        return self._extruder


class _MockMotionQueuing:
    def __init__(self) -> None:
        self.last_step_gen_time = 0.0


class _MockPrinter:
    def __init__(
        self,
        toolhead: _MockToolhead,
        motion_queuing: _MockMotionQueuing | None = None,
    ) -> None:
        self._toolhead = toolhead
        self._motion_queuing = motion_queuing

    def lookup_object(self, name: str, default: Any = None) -> Any:
        if name == "toolhead":
            return self._toolhead
        if name == "motion_queuing" and self._motion_queuing is not None:
            return self._motion_queuing
        return default


class _MockHeater:
    def __init__(self, reactor: _MockReactor, max_power: float = 1.0) -> None:
        self.reactor = reactor
        self._max_power = max_power
        self.current_temp = 25.0
        self.last_duty = 0.0
        self.printer: Any = None

    def get_name(self) -> str:
        return "extruder"

    def get_max_power(self) -> float:
        return self._max_power

    def get_temp(self, eventtime: float) -> tuple[float, float]:
        return (self.current_temp, 0.0)

    def set_pwm(self, read_time: float, value: float) -> None:
        self.last_duty = max(0.0, min(self._max_power, float(value)))


@dataclasses.dataclass
class KalicoMpcSimResult:
    """Closed-loop co-simulation results comparing real Kalico `ControlMPC` vs PID."""

    target_temp_c: float
    peak_flow_mm3_s: float
    mpc_peak_droop_c: float
    pid_peak_droop_c: float
    mpc_rms_err_c: float
    pid_rms_err_c: float
    mpc_peak_power_w: float
    droop_reduction_ratio: float
    t_s: list[float]
    mpc_temp_c: list[float]
    pid_temp_c: list[float]
    mpc_duty: list[float]
    flow_mm3_s: list[float]
    mpc_peak_overshoot_c: float = 0.0
    pid_peak_overshoot_c: float = 0.0
    mpc_max_viscosity_surge_pct: float = 0.0
    pid_max_viscosity_surge_pct: float = 0.0
    mpc_steady_state_bias_c: float = 0.0
    filament_lookahead_time_s: float = 0.0
    heater_lag_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_temp_c": round(self.target_temp_c, 2),
            "peak_flow_mm3_s": round(self.peak_flow_mm3_s, 2),
            "mpc_peak_droop_c": round(self.mpc_peak_droop_c, 3),
            "pid_peak_droop_c": round(self.pid_peak_droop_c, 3),
            "mpc_peak_overshoot_c": round(self.mpc_peak_overshoot_c, 3),
            "pid_peak_overshoot_c": round(self.pid_peak_overshoot_c, 3),
            "mpc_rms_err_c": round(self.mpc_rms_err_c, 3),
            "pid_rms_err_c": round(self.pid_rms_err_c, 3),
            "mpc_peak_power_w": round(self.mpc_peak_power_w, 2),
            "droop_reduction_ratio": round(self.droop_reduction_ratio, 2),
            "mpc_max_viscosity_surge_pct": round(self.mpc_max_viscosity_surge_pct, 2),
            "pid_max_viscosity_surge_pct": round(self.pid_max_viscosity_surge_pct, 2),
            "mpc_steady_state_bias_c": round(self.mpc_steady_state_bias_c, 4),
            "filament_lookahead_time_s": round(self.filament_lookahead_time_s, 4),
            "heater_lag_s": round(self.heater_lag_s, 4),
        }


def run_real_kalico_mpc_sim(
    kalico_repo: str | pathlib.Path,
    t_grid_s: np.ndarray,
    e_pos_mm: np.ndarray,
    *,
    fan_speed: np.ndarray | None = None,
    target_temp_c: float = 215.0,
    ambient_temp_c: float = 25.0,
    heater_power_w: float = 120.0,
    block_heat_capacity_j_k: float = 18.0,
    ambient_transfer_w_k: float = 0.25,
    fan_ambient_transfer_w_k: tuple[float, float, float] = (0.25, 0.32, 0.40),
    sensor_responsiveness: float = 0.18,
    filament_diameter_mm: float = 1.75,
    filament_density_g_cm3: float = 1.24,
    filament_heat_capacity_j_g_k: float = 1.80,
    dt_control_s: float = 0.10,
    filament_lookahead_time_s: float = 0.0,
    heater_lag_s: float = 0.0,
    lookahead_horizon_s: float | Any = None,
    viscosity_temp_coeff_per_c: float = 0.04,
) -> KalicoMpcSimResult:
    """Run Kalico's real `ControlMPC` closed-loop against a physical hotend thermal ODE."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    mpc_path = root / "klippy" / "extras" / "control_mpc.py"
    spec = importlib.util.spec_from_file_location("sil_kalico_control_mpc", mpc_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load Kalico control_mpc.py from {mpc_path}")
    mpc_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mpc_mod)

    t_arr = np.asarray(t_grid_s, dtype=np.float64)
    e_arr = np.asarray(e_pos_mm, dtype=np.float64)
    if fan_speed is None:
        fan_arr = np.zeros_like(t_arr)
    else:
        fan_arr = np.asarray(fan_speed, dtype=np.float64)

    # Filament cross-section area (mm^2) & thermal capacity per mm (J / (mm * K))
    fil_area_mm2 = math.pi * (filament_diameter_mm * 0.5) ** 2
    fil_c_per_mm = (fil_area_mm2 / 1000.0) * filament_density_g_cm3 * filament_heat_capacity_j_g_k

    reactor = _MockReactor()
    heater = _MockHeater(reactor, max_power=1.0)
    extruder = _MockExtruder(heater, t_arr, e_arr)
    toolhead = _MockToolhead(extruder)
    motion_queuing = _MockMotionQueuing() if lookahead_horizon_s is not None else None
    printer = _MockPrinter(toolhead, motion_queuing=motion_queuing)
    heater.printer = printer
    mock_fan = _MockFan(t_arr, fan_arr)

    profile = {
        "block_heat_capacity": block_heat_capacity_j_k,
        "ambient_transfer": ambient_transfer_w_k,
        "target_reach_time": 2.0,
        "heater_power": heater_power_w,
        "smoothing": 0.83,
        "sensor_responsiveness": sensor_responsiveness,
        "min_ambient_change": 1.0,
        "steady_state_rate": 0.5,
        "filament_diameter": filament_diameter_mm,
        "filament_density": filament_density_g_cm3,
        "filament_heat_capacity": filament_heat_capacity_j_g_k,
        "filament_lookahead_time": float(max(0.0, filament_lookahead_time_s)),
        "maximum_retract": 2.0,
        "filament_temp_src": (mpc_mod.FILAMENT_TEMP_SRC_AMBIENT,),
        "ambient_temp_sensor": None,
        "cooling_fan": mock_fan,
        "fan_ambient_transfer": list(fan_ambient_transfer_w_k),
    }

    heater.current_temp = target_temp_c
    mpc = mpc_mod.ControlMPC(profile, heater, load_clean=False, register=False)
    mpc.state_block_temp = target_temp_c
    mpc.state_sensor_temp = target_temp_c
    mpc.state_ambient_temp = ambient_temp_c
    # Initialize steady-state ambient holding power
    ss_power = (target_temp_c - ambient_temp_c) * ambient_transfer_w_k
    mpc.last_power = ss_power

    # Physical thermal plant state (two independent copies: MPC vs reactive PID)
    t_block_mpc = target_temp_c
    t_sens_mpc = target_temp_c
    p_eff_mpc = ss_power

    t_block_pid = target_temp_c
    t_sens_pid = target_temp_c
    p_eff_pid = ss_power
    # Well-tuned reactive PID for Tricorn Long (Kp=22, Ki=1.8, Kd=65 in Klipper scale / 255)
    pid_kp = 22.0 / 255.0
    pid_ki = 1.8 / 255.0
    pid_kd = 65.0 / 255.0
    pid_i_accum = ss_power / heater_power_w
    pid_prev_temp = target_temp_c

    t_start = float(t_arr[0])
    t_end = float(t_arr[-1])
    n_steps = max(2, int(round((t_end - t_start) / dt_control_s)) + 1)
    sim_t = np.linspace(t_start, t_end, n_steps)

    mpc_temps: list[float] = []
    pid_temps: list[float] = []
    mpc_duties: list[float] = []
    flows: list[float] = []

    substeps = 10
    dt_sub = dt_control_s / substeps

    def _ambient_h(f_spd: float) -> float:
        f = max(0.0, min(1.0, f_spd))
        fb = f * (len(fan_ambient_transfer_w_k) - 1)
        lo = int(math.floor(fb))
        hi = int(math.ceil(fb))
        if lo == hi:
            return fan_ambient_transfer_w_k[lo]
        frac = fb - lo
        return fan_ambient_transfer_w_k[lo] * (1.0 - frac) + fan_ambient_transfer_w_k[hi] * frac

    for k, tk in enumerate(sim_t):
        reactor.now = float(tk)
        if motion_queuing is not None:
            h_val = (
                float(lookahead_horizon_s(float(tk)))
                if callable(lookahead_horizon_s)
                else float(lookahead_horizon_s)
            )
            motion_queuing.last_step_gen_time = float(tk) + max(0.0, h_val)
        heater.current_temp = t_sens_mpc
        mpc.temperature_update(float(tk), t_sens_mpc, target_temp_c)
        duty_mpc = heater.last_duty

        # Reactive PID update on its own sensor state
        err_pid = target_temp_c - t_sens_pid
        deriv_pid = -(t_sens_pid - pid_prev_temp) / dt_control_s if k > 0 else 0.0
        pid_prev_temp = t_sens_pid
        pid_i_accum = max(0.0, min(1.0, pid_i_accum + pid_ki * err_pid * dt_control_s))
        duty_pid = max(0.0, min(1.0, pid_kp * err_pid + pid_i_accum + pid_kd * deriv_pid))

        # Extruder speed over [tk, tk + dt_control_s]
        e0 = float(np.interp(tk, t_arr, e_arr))
        e1 = float(np.interp(tk + dt_control_s, t_arr, e_arr))
        e_vel_mm_s = max(0.0, (e1 - e0) / dt_control_s)
        q_mm3_s = e_vel_mm_s * fil_area_mm2

        mpc_temps.append(t_block_mpc)
        pid_temps.append(t_block_pid)
        mpc_duties.append(duty_mpc)
        flows.append(q_mm3_s)

        h_amb = _ambient_h(float(np.interp(tk, t_arr, fan_arr)))
        p_mpc = duty_mpc * heater_power_w
        p_pid = duty_pid * heater_power_w

        lag_s = max(0.0, float(heater_lag_s))
        alpha_lag = (1.0 - math.exp(-dt_sub / lag_s)) if lag_s > 1e-6 else 1.0

        for _ in range(substeps):
            # Optional 1st-order heater-element-to-block thermal transport lag
            p_eff_mpc += (p_mpc - p_eff_mpc) * alpha_lag
            p_eff_pid += (p_pid - p_eff_pid) * alpha_lag

            # MPC physical plant
            q_amb_m = (t_block_mpc - ambient_temp_c) * h_amb
            q_fil_m = (t_block_mpc - ambient_temp_c) * e_vel_mm_s * fil_c_per_mm
            t_block_mpc += ((p_eff_mpc - q_amb_m - q_fil_m) / block_heat_capacity_j_k) * dt_sub
            t_sens_mpc += (t_block_mpc - t_sens_mpc) * sensor_responsiveness * dt_sub

            # PID physical plant
            q_amb_p = (t_block_pid - ambient_temp_c) * h_amb
            q_fil_p = (t_block_pid - ambient_temp_c) * e_vel_mm_s * fil_c_per_mm
            t_block_pid += ((p_eff_pid - q_amb_p - q_fil_p) / block_heat_capacity_j_k) * dt_sub
            t_sens_pid += (t_block_pid - t_sens_pid) * sensor_responsiveness * dt_sub

    mpc_err = target_temp_c - np.asarray(mpc_temps)
    pid_err = target_temp_c - np.asarray(pid_temps)
    mpc_peak_droop = float(np.max(np.maximum(0.0, mpc_err)))
    pid_peak_droop = float(np.max(np.maximum(0.0, pid_err)))
    mpc_peak_over = float(np.max(np.maximum(0.0, -mpc_err)))
    pid_peak_over = float(np.max(np.maximum(0.0, -pid_err)))
    mpc_rms = float(np.sqrt(np.mean(mpc_err**2)))
    pid_rms = float(np.sqrt(np.mean(pid_err**2)))
    peak_power_w = float(np.max(mpc_duties) * heater_power_w)
    ratio = pid_peak_droop / max(mpc_peak_droop, 1e-4)
    beta = max(0.0, float(viscosity_temp_coeff_per_c))
    mpc_visc_surge = (math.exp(beta * mpc_peak_droop) - 1.0) * 100.0
    pid_visc_surge = (math.exp(beta * pid_peak_droop) - 1.0) * 100.0
    # Steady-state bias measured over the final 10% of the trace
    tail_n = max(2, len(mpc_err) // 10)
    mpc_ss_bias = float(np.mean(mpc_err[-tail_n:]))

    return KalicoMpcSimResult(
        target_temp_c=target_temp_c,
        peak_flow_mm3_s=float(np.max(flows)),
        mpc_peak_droop_c=mpc_peak_droop,
        pid_peak_droop_c=pid_peak_droop,
        mpc_rms_err_c=mpc_rms,
        pid_rms_err_c=pid_rms,
        mpc_peak_power_w=peak_power_w,
        droop_reduction_ratio=ratio,
        t_s=[float(x) for x in sim_t],
        mpc_temp_c=mpc_temps,
        pid_temp_c=pid_temps,
        mpc_duty=mpc_duties,
        flow_mm3_s=flows,
        mpc_peak_overshoot_c=mpc_peak_over,
        pid_peak_overshoot_c=pid_peak_over,
        mpc_max_viscosity_surge_pct=mpc_visc_surge,
        pid_max_viscosity_surge_pct=pid_visc_surge,
        mpc_steady_state_bias_c=mpc_ss_bias,
        filament_lookahead_time_s=float(max(0.0, filament_lookahead_time_s)),
        heater_lag_s=float(max(0.0, heater_lag_s)),
    )


@dataclasses.dataclass
class ExtruderMpcBenchResult:
    """Combined real `kin_extruder.c` PA + real `control_mpc.py` SIL bench result."""

    passed: bool
    linear_pa_peak_e_vel_mm_s: float
    tanh_pa_peak_e_vel_mm_s: float
    recipr_pa_peak_e_vel_mm_s: float
    linear_pa_peak_e_acc_mm_s2: float
    recipr_pa_peak_e_acc_mm_s2: float
    recipr_vs_linear_acc_reduction_pct: float
    mpc_result: KalicoMpcSimResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "linear_pa_peak_e_vel_mm_s": round(self.linear_pa_peak_e_vel_mm_s, 2),
            "tanh_pa_peak_e_vel_mm_s": round(self.tanh_pa_peak_e_vel_mm_s, 2),
            "recipr_pa_peak_e_vel_mm_s": round(self.recipr_pa_peak_e_vel_mm_s, 2),
            "linear_pa_peak_e_acc_mm_s2": round(self.linear_pa_peak_e_acc_mm_s2, 1),
            "recipr_pa_peak_e_acc_mm_s2": round(self.recipr_pa_peak_e_acc_mm_s2, 1),
            "recipr_vs_linear_acc_reduction_pct": round(self.recipr_vs_linear_acc_reduction_pct, 2),
            "mpc": self.mpc_result.to_dict(),
        }


def run_kalico_extruder_mpc_bench(
    kalico_repo: str | pathlib.Path,
    *,
    peak_flow_mm3_s: float = 75.0,
    pa_linear_s: float = 0.28,
    pa_recipr_params: tuple[float, float, float] = (0.08, 0.60, 4.0),
    pa_tanh_params: tuple[float, float, float] = (0.08, 0.55, 4.0),
    smooth_time_s: float = 0.020,
    filament_diameter_mm: float = 1.75,
) -> ExtruderMpcBenchResult:
    """Run end-to-end SIL benchmark on Kalico's real `kin_extruder.c` and `control_mpc.py`."""
    ext = CompiledKalicoExtruder(kalico_repo)
    fil_area = math.pi * (filament_diameter_mm * 0.5) ** 2
    e_cruise_mm_s = peak_flow_mm3_s / fil_area  # ~31.2 mm/s at 75 mm^3/s

    # Build a 6-second realistic print profile:
    # 0.0..1.0 s: idle (0 flow)
    # 1.0..1.05 s: accel to 75 mm^3/s (high-accel corner exit)
    # 1.05..3.50 s: sustained 75 mm^3/s burst (tests MPC enthalpy feedforward!)
    # 3.50..3.55 s: decel to 0 (high-decel corner entry)
    # 3.55..6.00 s: idle recovery
    t_acc = 0.05
    a_e = e_cruise_mm_s / t_acc
    d_acc = 0.5 * a_e * t_acc**2
    t_cruise = 2.45
    d_cruise = e_cruise_mm_s * t_cruise

    print_times = [0.0, 1.0, 1.0 + t_acc, 1.0 + t_acc + t_cruise, 1.0 + 2 * t_acc + t_cruise]
    move_ts = [1.0, t_acc, t_cruise, t_acc, 2.45]
    start_es = [0.0, 0.0, d_acc, d_acc + d_cruise, 2 * d_acc + d_cruise]
    axis_rs = [0.0, 1.0, 1.0, 1.0, 0.0]
    start_vs = [0.0, 0.0, e_cruise_mm_s, e_cruise_mm_s, 0.0]
    half_accels = [0.0, 0.5 * a_e, 0.0, -0.5 * a_e, 0.0]

    dt_eval = 0.001  # 1 kHz for exact C-level velocity/accel differentiation
    t_grid = np.arange(0.0, 6.0 + 0.5 * dt_eval, dt_eval, dtype=np.float64)

    e_lin = ext.eval_moves(
        print_time_s=print_times,
        move_t_s=move_ts,
        start_e_mm=start_es,
        axis_r=axis_rs,
        start_v_mm_s=start_vs,
        half_accel_mm_s2=half_accels,
        t_grid_s=t_grid,
        model="linear",
        pa_params=(pa_linear_s,),
        smooth_time_s=smooth_time_s,
    )
    e_tanh = ext.eval_moves(
        print_time_s=print_times,
        move_t_s=move_ts,
        start_e_mm=start_es,
        axis_r=axis_rs,
        start_v_mm_s=start_vs,
        half_accel_mm_s2=half_accels,
        t_grid_s=t_grid,
        model="tanh",
        pa_params=pa_tanh_params,
        smooth_time_s=smooth_time_s,
    )
    e_rec = ext.eval_moves(
        print_time_s=print_times,
        move_t_s=move_ts,
        start_e_mm=start_es,
        axis_r=axis_rs,
        start_v_mm_s=start_vs,
        half_accel_mm_s2=half_accels,
        t_grid_s=t_grid,
        model="recipr",
        pa_params=pa_recipr_params,
        smooth_time_s=smooth_time_s,
    )

    v_lin = np.gradient(e_lin, dt_eval)
    v_tanh = np.gradient(e_tanh, dt_eval)
    v_rec = np.gradient(e_rec, dt_eval)
    a_lin = np.gradient(v_lin, dt_eval)
    a_rec = np.gradient(v_rec, dt_eval)

    lin_pk_v = float(np.max(np.abs(v_lin)))
    tanh_pk_v = float(np.max(np.abs(v_tanh)))
    rec_pk_v = float(np.max(np.abs(v_rec)))
    lin_pk_a = float(np.max(np.abs(a_lin)))
    rec_pk_a = float(np.max(np.abs(a_rec)))
    acc_red_pct = (1.0 - rec_pk_a / max(lin_pk_a, 1e-6)) * 100.0

    # Fan ramps up during high-flow bridge segment (2.0..3.5s) to exercise fan_ambient_transfer
    fan_arr = np.where((t_grid >= 2.0) & (t_grid <= 3.5), 1.0, 0.0)
    mpc_res = run_real_kalico_mpc_sim(
        kalico_repo,
        t_grid,
        e_rec,
        fan_speed=fan_arr,
        filament_diameter_mm=filament_diameter_mm,
    )

    passed = (
        math.isfinite(rec_pk_v)
        and math.isfinite(rec_pk_a)
        and rec_pk_a < lin_pk_a
        and mpc_res.mpc_peak_droop_c < mpc_res.pid_peak_droop_c
        and mpc_res.droop_reduction_ratio >= 1.5
    )

    return ExtruderMpcBenchResult(
        passed=passed,
        linear_pa_peak_e_vel_mm_s=lin_pk_v,
        tanh_pa_peak_e_vel_mm_s=tanh_pk_v,
        recipr_pa_peak_e_vel_mm_s=rec_pk_v,
        linear_pa_peak_e_acc_mm_s2=lin_pk_a,
        recipr_pa_peak_e_acc_mm_s2=rec_pk_a,
        recipr_vs_linear_acc_reduction_pct=acc_red_pct,
        mpc_result=mpc_res,
    )


@dataclasses.dataclass
class MpcLookaheadABResult:
    """Closed-loop A/B comparison of `ControlMPC` with & without `filament_lookahead_time` on a lagged hotend."""

    passed: bool
    heater_lag_s: float
    lookahead_time_s: float
    peak_flow_mm3_s: float
    baseline_droop_c: float
    lookahead_droop_c: float
    droop_reduction_pct: float
    baseline_overshoot_c: float
    lookahead_overshoot_c: float
    overshoot_reduction_pct: float
    baseline_rms_err_c: float
    lookahead_rms_err_c: float
    baseline_viscosity_surge_pct: float
    lookahead_viscosity_surge_pct: float
    lookahead_steady_state_bias_c: float
    pid_droop_c: float
    baseline: KalicoMpcSimResult = dataclasses.field(repr=False)
    lookahead: KalicoMpcSimResult = dataclasses.field(repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "heater_lag_s": round(self.heater_lag_s, 4),
            "lookahead_time_s": round(self.lookahead_time_s, 4),
            "peak_flow_mm3_s": round(self.peak_flow_mm3_s, 2),
            "baseline_droop_c": round(self.baseline_droop_c, 3),
            "lookahead_droop_c": round(self.lookahead_droop_c, 3),
            "droop_reduction_pct": round(self.droop_reduction_pct, 2),
            "baseline_overshoot_c": round(self.baseline_overshoot_c, 3),
            "lookahead_overshoot_c": round(self.lookahead_overshoot_c, 3),
            "overshoot_reduction_pct": round(self.overshoot_reduction_pct, 2),
            "baseline_rms_err_c": round(self.baseline_rms_err_c, 3),
            "lookahead_rms_err_c": round(self.lookahead_rms_err_c, 3),
            "baseline_viscosity_surge_pct": round(self.baseline_viscosity_surge_pct, 2),
            "lookahead_viscosity_surge_pct": round(self.lookahead_viscosity_surge_pct, 2),
            "lookahead_steady_state_bias_c": round(self.lookahead_steady_state_bias_c, 4),
            "pid_droop_c": round(self.pid_droop_c, 3),
        }


def run_mpc_lookahead_ab_bench(
    kalico_repo: str | pathlib.Path,
    *,
    peak_flow_mm3_s: float = 65.0,
    heater_lag_s: float = 0.35,
    lookahead_time_s: float = 0.30,
    nominal_horizon_s: float = 0.65,
    starvation_horizon_s: float = 0.14,
    filament_diameter_mm: float = 1.75,
) -> MpcLookaheadABResult:
    """Compare real Kalico `ControlMPC` (`lookahead=0` vs `lookahead>0`) on a lagged hotend with finite lookahead horizon."""
    dt_grid = 0.005
    t_grid = np.arange(0.0, 12.0 + 0.5 * dt_grid, dt_grid, dtype=np.float64)
    fil_area = math.pi * (filament_diameter_mm * 0.5) ** 2
    e_vel_peak = peak_flow_mm3_s / fil_area

    # Two-phase extrusion waveform:
    # Phase 1 (1.0..3.2 s burst -> 3.2..6.5 s settle): nominal 0.65 s lookahead horizon,
    #   constant fan -> cleanly isolates filament_lookahead_time droop & overshoot reduction.
    # Phase 2 (6.8..7.8 s burst -> 7.8..12.0 s settle): temporary lookahead starvation dip
    #   (horizon drops to 0.14 s) to verify safe lead clamping & zero steady-state bias.
    e_vel = np.zeros_like(t_grid)
    burst1 = (t_grid >= 1.0) & (t_grid < 3.2)
    burst2 = (t_grid >= 6.8) & (t_grid < 7.8)
    e_vel[burst1] = e_vel_peak
    e_vel[burst2] = 0.5 * e_vel_peak
    e_pos = np.cumsum(e_vel) * dt_grid
    fan_arr = np.zeros_like(t_grid)

    def _horizon_schedule(t_now: float) -> float:
        if 6.5 <= t_now <= 7.5:
            return float(starvation_horizon_s)
        return float(nominal_horizon_s)

    base = run_real_kalico_mpc_sim(
        kalico_repo,
        t_grid,
        e_pos,
        fan_speed=fan_arr,
        filament_diameter_mm=filament_diameter_mm,
        filament_lookahead_time_s=0.0,
        heater_lag_s=heater_lag_s,
        lookahead_horizon_s=_horizon_schedule,
    )
    la = run_real_kalico_mpc_sim(
        kalico_repo,
        t_grid,
        e_pos,
        fan_speed=fan_arr,
        filament_diameter_mm=filament_diameter_mm,
        filament_lookahead_time_s=lookahead_time_s,
        heater_lag_s=heater_lag_s,
        lookahead_horizon_s=_horizon_schedule,
    )

    droop_red = (1.0 - la.mpc_peak_droop_c / max(base.mpc_peak_droop_c, 1e-6)) * 100.0
    over_red = (1.0 - la.mpc_peak_overshoot_c / max(base.mpc_peak_overshoot_c, 1e-6)) * 100.0
    passed = (
        math.isfinite(la.mpc_peak_droop_c)
        and math.isfinite(la.mpc_peak_overshoot_c)
        and la.mpc_peak_droop_c < base.mpc_peak_droop_c * 0.65
        and la.mpc_peak_overshoot_c < base.mpc_peak_overshoot_c * 0.75
        and abs(la.mpc_steady_state_bias_c) < 0.15
    )

    return MpcLookaheadABResult(
        passed=passed,
        heater_lag_s=heater_lag_s,
        lookahead_time_s=lookahead_time_s,
        peak_flow_mm3_s=la.peak_flow_mm3_s,
        baseline_droop_c=base.mpc_peak_droop_c,
        lookahead_droop_c=la.mpc_peak_droop_c,
        droop_reduction_pct=droop_red,
        baseline_overshoot_c=base.mpc_peak_overshoot_c,
        lookahead_overshoot_c=la.mpc_peak_overshoot_c,
        overshoot_reduction_pct=over_red,
        baseline_rms_err_c=base.mpc_rms_err_c,
        lookahead_rms_err_c=la.mpc_rms_err_c,
        baseline_viscosity_surge_pct=base.mpc_max_viscosity_surge_pct,
        lookahead_viscosity_surge_pct=la.mpc_max_viscosity_surge_pct,
        lookahead_steady_state_bias_c=la.mpc_steady_state_bias_c,
        pid_droop_c=base.pid_peak_droop_c,
        baseline=base,
        lookahead=la,
    )

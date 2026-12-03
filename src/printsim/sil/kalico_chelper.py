"""Host-compiled ctypes wrapper around Kalico's real C motion-queue & smoother engine.

Compiles Kalico's production ``klippy/chelper/integrate.c``, ``trapq.c``, and
``kin_shaper.c`` directly from a local Kalico checkout into a SHA-256 cached
shared library under ``.cache/sil/`` and exposes exact C-level polynomial
input-smoother integration over real ``struct trapq`` motion queues.
"""

from __future__ import annotations

import ctypes
import hashlib
import pathlib
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from typing import Any

import numpy as np


_CHELPER_C_SOURCES = ("integrate.c", "trapq.c", "kin_shaper.c")
_CHELPER_HEADERS = (
    "integrate.h",
    "trapq.h",
    "kin_shaper.h",
    "itersolve.h",
    "list.h",
    "compiler.h",
)

_CHELPER_HARNESS_C = r"""
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include "compiler.h"
#include "integrate.h"
#include "itersolve.h"
#include "kin_shaper.h"
#include "trapq.h"

/* External declarations for kin_shaper.c visible API */
struct stepper_kinematics *input_shaper_alloc(void);
int input_shaper_set_sk(struct stepper_kinematics *sk,
                        struct stepper_kinematics *orig_sk);
int input_shaper_set_smoother_params(struct stepper_kinematics *sk, char axis,
                                     int n, double a[], double t_sm);

/* Passthrough 1D X-axis kinematics: returns exact X coordinate of move */
static double
sil_passthrough_x_cb(struct stepper_kinematics *sk, struct move *m,
                     double move_time)
{
    (void)sk;
    return move_get_coord(m, move_time).x;
}

/* Extend head_sentinel safely before t_min so range_integrate never walks
 * past the sentinel node when looking backward by hst - t_offs. */
static void
sil_prepare_sentinels(struct trapq *tq, double t_min, double t_sm)
{
    trapq_check_sentinels(tq);
    struct move *head = list_first_entry(&tq->moves, struct move, node);
    struct move *tail = list_last_entry(&tq->moves, struct move, node);
    struct move *first = list_next_entry(head, node);
    if (first == tail)
        return;

    double pre_pad = 1000.0;
    if (t_min < first->print_time)
        pre_pad += (first->print_time - t_min);
    if (t_sm > 0.0)
        pre_pad += 2.0 * t_sm;

    head->start_pos = first->start_pos;
    head->axes_r.x = 0.0;
    head->axes_r.y = 0.0;
    head->axes_r.z = 0.0;
    head->start_v = 0.0;
    head->half_accel = 0.0;
    head->print_time = first->print_time - pre_pad;
    head->move_t = pre_pad;
}

/* Evaluate a prepared trapq through Kalico's real input_shaper smoother on
 * every timestamp in t_grid[0..n_t-1]. Returns 0 on success, -1 on error. */
static int
sil_eval_trapq(struct trapq *tq,
               int n_coeffs, const double *coeffs, double t_sm,
               int n_t, const double *t_grid, double *out_pos)
{
    if (n_t <= 0)
        return 0;

    struct move *head = list_first_entry(&tq->moves, struct move, node);
    struct move *tail = list_last_entry(&tq->moves, struct move, node);
    if (list_next_entry(head, node) == tail) {
        for (int i = 0; i < n_t; ++i)
            out_pos[i] = 0.0;
        return 0;
    }

    double t_min = t_grid[0];
    for (int i = 1; i < n_t; ++i) {
        if (t_grid[i] < t_min)
            t_min = t_grid[i];
    }
    sil_prepare_sentinels(tq, t_min, t_sm);

    struct stepper_kinematics orig_sk;
    memset(&orig_sk, 0, sizeof(orig_sk));
    orig_sk.active_flags = AF_X;
    orig_sk.calc_position_cb = sil_passthrough_x_cb;

    struct stepper_kinematics *sk = input_shaper_alloc();
    if (!sk)
        return -1;
    if (input_shaper_set_sk(sk, &orig_sk) != 0) {
        free(sk);
        return -1;
    }

    if (t_sm > 0.0 && n_coeffs >= 2) {
        double tmp_c[12];
        if (n_coeffs > 12) {
            free(sk);
            return -1;
        }
        memcpy(tmp_c, coeffs, (size_t)n_coeffs * sizeof(double));
        if (input_shaper_set_smoother_params(sk, 'x', n_coeffs, tmp_c, t_sm) != 0) {
            free(sk);
            return -1;
        }
    }

    struct move *cur = list_next_entry(head, node);
    for (int i = 0; i < n_t; ++i) {
        double t = t_grid[i];
        while (cur != tail && t > cur->print_time + cur->move_t)
            cur = list_next_entry(cur, node);
        while (cur != head && t < cur->print_time)
            cur = list_prev_entry(cur, node);
        double move_time = t - cur->print_time;
        out_pos[i] = sk->calc_position_cb(sk, cur, move_time);
    }

    free(sk);
    return 0;
}

/* Query exact smoother time offset t_offs from real integrate.c init_smoother */
int
sil_get_smoother_offset(int n_coeffs, const double *coeffs, double t_sm,
                        double *out_t_offs)
{
    struct smoother sm;
    if (init_smoother(n_coeffs, coeffs, t_sm, &sm) != 0)
        return -1;
    *out_t_offs = sm.t_offs;
    return 0;
}

/* Smooth a list of 1D trapezoidal moves via real trapq_append + kin_shaper.c */
int
sil_smooth_1d_trapezoids(
    int n_moves,
    const double *start_t,
    const double *accel_t,
    const double *cruise_t,
    const double *decel_t,
    const double *start_pos,
    const double *start_v,
    const double *cruise_v,
    const double *accel,
    const double *axis_r,
    int n_coeffs, const double *coeffs, double t_sm,
    int n_t, const double *t_grid, double *out_pos)
{
    struct trapq *tq = trapq_alloc();
    if (!tq)
        return -1;

    for (int i = 0; i < n_moves; ++i) {
        trapq_append(
            tq,
            start_t[i],
            accel_t[i],
            cruise_t[i],
            decel_t[i],
            start_pos[i], 0.0, 0.0,
            axis_r[i], 0.0, 0.0,
            start_v[i],
            cruise_v[i],
            accel[i]
        );
    }

    int rc = sil_eval_trapq(tq, n_coeffs, coeffs, t_sm, n_t, t_grid, out_pos);
    trapq_free(tq);
    return rc;
}

/* Smooth a list of raw 1D parabolic/linear segments (t0, dur, x0, v0, half_a) */
int
sil_smooth_1d_segments(
    int n_segs,
    const double *t0,
    const double *dur,
    const double *start_pos,
    const double *start_v,
    const double *half_accel,
    int n_coeffs, const double *coeffs, double t_sm,
    int n_t, const double *t_grid, double *out_pos)
{
    struct trapq *tq = trapq_alloc();
    if (!tq)
        return -1;

    for (int i = 0; i < n_segs; ++i) {
        if (dur[i] <= 0.0)
            continue;
        struct move *m = move_alloc();
        m->print_time = t0[i];
        m->move_t = dur[i];
        m->start_pos.x = start_pos[i];
        m->axes_r.x = 1.0;
        m->start_v = start_v[i];
        m->half_accel = half_accel[i];
        trapq_add_move(tq, m);
    }

    int rc = sil_eval_trapq(tq, n_coeffs, coeffs, t_sm, n_t, t_grid, out_pos);
    trapq_free(tq);
    return rc;
}

/* Fit C0-continuous piecewise-parabolic/linear segments to a sampled 1D profile
 * (t_grid, x_raw) and evaluate Kalico's real C smoother on t_grid. */
int
sil_smooth_sampled_profile(
    int n_t,
    const double *t_grid,
    const double *x_raw,
    double tol_mm,
    int n_coeffs, const double *coeffs, double t_sm,
    double *out_pos)
{
    if (n_t <= 0)
        return 0;
    if (n_t == 1) {
        out_pos[0] = x_raw[0];
        return 0;
    }

    struct trapq *tq = trapq_alloc();
    if (!tq)
        return -1;

    int i = 0;
    while (i < n_t - 1) {
        int emitted_parabola = 0;
        if (i + 3 < n_t) {
            double dt1 = t_grid[i + 1] - t_grid[i];
            double dt2 = t_grid[i + 2] - t_grid[i];
            double dt3 = t_grid[i + 3] - t_grid[i];
            if (dt1 > 0.0 && dt2 > dt1 && dt3 > dt2) {
                double v1 = (x_raw[i + 1] - x_raw[i]) / dt1;
                double v2 = (x_raw[i + 2] - x_raw[i]) / dt2;
                double half_a = (v2 - v1) / (dt2 - dt1);
                double v0 = v1 - half_a * dt1;
                double pred3 = x_raw[i] + (v0 + half_a * dt3) * dt3;
                if (fabs(pred3 - x_raw[i + 3]) <= tol_mm) {
                    int j = i + 4;
                    while (j < n_t) {
                        double dtj = t_grid[j] - t_grid[i];
                        double pred = x_raw[i] + (v0 + half_a * dtj) * dtj;
                        if (fabs(pred - x_raw[j]) > tol_mm)
                            break;
                        j++;
                    }
                    int end_idx = j - 1;
                    double dur = t_grid[end_idx] - t_grid[i];
                    /* Enforce exact C0 continuity at segment end */
                    double v0_exact = (x_raw[end_idx] - x_raw[i]) / dur - half_a * dur;
                    struct move *m = move_alloc();
                    m->print_time = t_grid[i];
                    m->move_t = dur;
                    m->start_pos.x = x_raw[i];
                    m->axes_r.x = 1.0;
                    m->start_v = v0_exact;
                    m->half_accel = half_a;
                    trapq_add_move(tq, m);
                    i = end_idx;
                    emitted_parabola = 1;
                }
            }
        }
        if (!emitted_parabola) {
            double dur = t_grid[i + 1] - t_grid[i];
            if (dur > 0.0) {
                struct move *m = move_alloc();
                m->print_time = t_grid[i];
                m->move_t = dur;
                m->start_pos.x = x_raw[i];
                m->axes_r.x = 1.0;
                m->start_v = (x_raw[i + 1] - x_raw[i]) / dur;
                m->half_accel = 0.0;
                trapq_add_move(tq, m);
            }
            i++;
        }
    }

    int rc = sil_eval_trapq(tq, n_coeffs, coeffs, t_sm, n_t, t_grid, out_pos);
    trapq_free(tq);
    return rc;
}
"""


def _resolve_chelper_dir(kalico_repo: str | pathlib.Path) -> pathlib.Path:
    """Resolve the ``klippy/chelper`` directory from a Kalico repo or chelper path."""
    root = pathlib.Path(kalico_repo).expanduser().resolve()
    if (root / "integrate.c").is_file() and (root / "trapq.c").is_file():
        return root
    chelper = root / "klippy" / "chelper"
    if (chelper / "integrate.c").is_file() and (chelper / "trapq.c").is_file():
        return chelper
    raise FileNotFoundError(
        f"Kalico chelper sources (integrate.c, trapq.c) not found under {root}"
    )


def is_kalico_chelper_available(
    kalico_repo: str | pathlib.Path | None = None,
) -> bool:
    """Return True if ``gcc`` and Kalico's ``klippy/chelper`` C sources are available."""
    if shutil.which("gcc") is None:
        return False
    if kalico_repo is None:
        kalico_repo = pathlib.Path(__file__).resolve().parents[4] / "kalico"
    try:
        chelper = _resolve_chelper_dir(kalico_repo)
        return all(
            (chelper / f).is_file() for f in (*_CHELPER_C_SOURCES, *_CHELPER_HEADERS)
        )
    except OSError:
        return False


def _unnormalize_coeffs(
    coeffs: Sequence[float],
    t_sm: float,
    normalized: bool,
) -> np.ndarray:
    """Convert smoother coefficients to dimensionless ascending form for C ``init_smoother``.

    Kalico's C ``init_smoother(n, a, t_sm, &sm)`` expects ascending coefficients
    ``a[i]`` over ``tau in [-0.5, 0.5]`` (as returned by ``shaper_defs`` with
    ``normalize_coeffs=False``). When ``normalized=True`` (the default return of
    ``shaper_defs`` ``init_func``), ``c[i] = a[i] / t_sm**(i + 1)``, so this
    recovers ``a[i] = c[i] * t_sm**(i + 1)``.
    """
    arr = np.asarray(coeffs, dtype=np.float64).ravel()
    if not normalized or t_sm <= 0.0 or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float64)
    powers = t_sm ** np.arange(1, arr.size + 1, dtype=np.float64)
    return np.ascontiguousarray(arr * powers, dtype=np.float64)


class CompiledIntegrateSmoother:
    """Host-compiled ctypes wrapper around Kalico's real C ``integrate.c`` + ``trapq.c``."""

    def __init__(
        self,
        kalico_repo: str | pathlib.Path,
        cache_dir: pathlib.Path | None = None,
    ) -> None:
        chelper_dir = _resolve_chelper_dir(kalico_repo)
        missing = [
            f
            for f in (*_CHELPER_C_SOURCES, *_CHELPER_HEADERS)
            if not (chelper_dir / f).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Missing Kalico chelper files in {chelper_dir}: {', '.join(missing)}"
            )

        hasher = hashlib.sha256()
        for fname in (*_CHELPER_C_SOURCES, *_CHELPER_HEADERS):
            hasher.update(fname.encode("utf-8"))
            hasher.update((chelper_dir / fname).read_bytes())
        hasher.update(_CHELPER_HARNESS_C.encode("utf-8"))
        digest = hasher.hexdigest()[:16]

        if cache_dir is None:
            cache_dir = pathlib.Path(__file__).resolve().parents[3] / ".cache" / "sil"
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"kalico_chelper_{digest}.so"

        if not so_path.is_file():
            with tempfile.TemporaryDirectory() as td:
                tmp = pathlib.Path(td)
                harness = tmp / "harness.c"
                harness.write_text(_CHELPER_HARNESS_C)
                cmd = [
                    "gcc",
                    "-O2",
                    "-shared",
                    "-fPIC",
                    "-Wno-unused-function",
                    "-Wno-unused-parameter",
                    "-Wno-attributes",
                    f"-I{chelper_dir}",
                    *(str(chelper_dir / f) for f in _CHELPER_C_SOURCES),
                    str(harness),
                    "-lm",
                    "-o",
                    str(so_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile Kalico chelper C smoother:\n{proc.stderr}"
                    )

        lib = ctypes.CDLL(str(so_path))
        dbl_p = ctypes.POINTER(ctypes.c_double)

        lib.sil_get_smoother_offset.argtypes = [
            ctypes.c_int,
            dbl_p,
            ctypes.c_double,
            dbl_p,
        ]
        lib.sil_get_smoother_offset.restype = ctypes.c_int

        lib.sil_smooth_1d_trapezoids.argtypes = [
            ctypes.c_int,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            ctypes.c_int,
            dbl_p,
            ctypes.c_double,
            ctypes.c_int,
            dbl_p,
            dbl_p,
        ]
        lib.sil_smooth_1d_trapezoids.restype = ctypes.c_int

        lib.sil_smooth_1d_segments.argtypes = [
            ctypes.c_int,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            dbl_p,
            ctypes.c_int,
            dbl_p,
            ctypes.c_double,
            ctypes.c_int,
            dbl_p,
            dbl_p,
        ]
        lib.sil_smooth_1d_segments.restype = ctypes.c_int

        lib.sil_smooth_sampled_profile.argtypes = [
            ctypes.c_int,
            dbl_p,
            dbl_p,
            ctypes.c_double,
            ctypes.c_int,
            dbl_p,
            ctypes.c_double,
            dbl_p,
        ]
        lib.sil_smooth_sampled_profile.restype = ctypes.c_int

        self._lib = lib
        self.chelper_dir = chelper_dir
        self.so_path = so_path

    def get_smoother_offset(
        self,
        coeffs: Sequence[float],
        t_sm: float,
        *,
        normalized: bool = False,
    ) -> float:
        """Return the exact smoother time offset ``t_offs`` (seconds) from C ``init_smoother``."""
        c_arr = _unnormalize_coeffs(coeffs, float(t_sm), normalized)
        out = ctypes.c_double(0.0)
        rc = self._lib.sil_get_smoother_offset(
            int(c_arr.size),
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(t_sm),
            ctypes.byref(out),
        )
        if rc != 0:
            raise ValueError(
                f"Kalico init_smoother rejected kernel (n={c_arr.size}, t_sm={t_sm})"
            )
        return float(out.value)

    def smooth_1d_moves(
        self,
        moves: Sequence[Sequence[float]],
        coeffs: Sequence[float],
        t_sm: float,
        t_grid: np.ndarray | Sequence[float],
        *,
        normalized: bool = False,
    ) -> np.ndarray:
        """Integrate Kalico's real C smoother over a ``struct trapq`` populated from ``moves``.

        Parameters
        ----------
        moves:
            Sequence of 1D moves, all in one of two formats:
              - 8-tuple (or 9-tuple) trapezoidal moves:
                ``(start_t, accel_t, cruise_t, decel_t, start_pos, start_v, cruise_v, accel[, axis_r])``
              - 5-tuple parabolic/linear segments:
                ``(t0, duration, start_pos, start_v, half_accel)``
        coeffs:
            Polynomial smoother coefficients in ascending power order.
        t_sm:
            Smoother window duration in seconds. Pass ``0.0`` to evaluate the
            unsmoothed ``trapq`` position directly.
        t_grid:
            Timestamps (seconds) at which to evaluate the smoothed position.
        normalized:
            Set ``True`` if ``coeffs`` came from ``shaper_defs`` with
            ``normalize_coeffs=True`` (the default of ``init_func``). Set
            ``False`` (default) if ``coeffs`` are dimensionless over
            ``tau in [-0.5, 0.5]`` (``normalize_coeffs=False``).
        """
        t_orig = np.asarray(t_grid, dtype=np.float64)
        t_flat = np.ascontiguousarray(t_orig.ravel(), dtype=np.float64)
        n_t = int(t_flat.size)
        if n_t == 0:
            return np.empty_like(t_orig, dtype=np.float64)
        if len(moves) == 0:
            return np.zeros_like(t_orig, dtype=np.float64)

        c_arr = _unnormalize_coeffs(coeffs, float(t_sm), normalized)
        out = np.empty(n_t, dtype=np.float64)
        dbl_p = ctypes.POINTER(ctypes.c_double)

        first_len = len(moves[0])
        if first_len == 5:
            arr = np.asarray(moves, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 5:
                raise ValueError("All 5-tuple segment moves must have length 5")
            t0 = np.ascontiguousarray(arr[:, 0])
            dur = np.ascontiguousarray(arr[:, 1])
            spos = np.ascontiguousarray(arr[:, 2])
            svel = np.ascontiguousarray(arr[:, 3])
            hacc = np.ascontiguousarray(arr[:, 4])
            rc = self._lib.sil_smooth_1d_segments(
                int(arr.shape[0]),
                t0.ctypes.data_as(dbl_p),
                dur.ctypes.data_as(dbl_p),
                spos.ctypes.data_as(dbl_p),
                svel.ctypes.data_as(dbl_p),
                hacc.ctypes.data_as(dbl_p),
                int(c_arr.size),
                c_arr.ctypes.data_as(dbl_p),
                float(t_sm),
                n_t,
                t_flat.ctypes.data_as(dbl_p),
                out.ctypes.data_as(dbl_p),
            )
        elif first_len in (8, 9):
            arr = np.asarray(moves, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] not in (8, 9):
                raise ValueError("All trapezoidal moves must have length 8 or 9")
            start_t = np.ascontiguousarray(arr[:, 0])
            accel_t = np.ascontiguousarray(arr[:, 1])
            cruise_t = np.ascontiguousarray(arr[:, 2])
            decel_t = np.ascontiguousarray(arr[:, 3])
            start_pos = np.ascontiguousarray(arr[:, 4])
            start_v = np.ascontiguousarray(arr[:, 5])
            cruise_v = np.ascontiguousarray(arr[:, 6])
            accel = np.ascontiguousarray(arr[:, 7])
            axis_r = (
                np.ascontiguousarray(arr[:, 8])
                if arr.shape[1] == 9
                else np.ones(arr.shape[0], dtype=np.float64)
            )
            rc = self._lib.sil_smooth_1d_trapezoids(
                int(arr.shape[0]),
                start_t.ctypes.data_as(dbl_p),
                accel_t.ctypes.data_as(dbl_p),
                cruise_t.ctypes.data_as(dbl_p),
                decel_t.ctypes.data_as(dbl_p),
                start_pos.ctypes.data_as(dbl_p),
                start_v.ctypes.data_as(dbl_p),
                cruise_v.ctypes.data_as(dbl_p),
                accel.ctypes.data_as(dbl_p),
                axis_r.ctypes.data_as(dbl_p),
                int(c_arr.size),
                c_arr.ctypes.data_as(dbl_p),
                float(t_sm),
                n_t,
                t_flat.ctypes.data_as(dbl_p),
                out.ctypes.data_as(dbl_p),
            )
        else:
            raise ValueError(
                f"Expected 5-tuple segments or 8/9-tuple trapezoidal moves, got length {first_len}"
            )

        if rc != 0:
            raise RuntimeError(
                f"Kalico chelper C smoother failed (rc={rc}, n_coeffs={c_arr.size}, t_sm={t_sm})"
            )
        return out.reshape(t_orig.shape)

    def smooth_axis_profile(
        self,
        t_grid: np.ndarray | Sequence[float],
        x_raw: np.ndarray | Sequence[float],
        coeffs: Sequence[float],
        t_sm: float,
        *,
        normalized: bool = False,
        tol_mm: float = 1e-7,
    ) -> np.ndarray:
        """Smooth a sampled 1D axis trajectory ``(t_grid, x_raw)`` via real Kalico C ``integrate.c``.

        Fits C0-continuous piecewise-parabolic/linear segments to ``(t_grid, x_raw)``
        within ``tol_mm`` directly in C, loads them into a real ``struct trapq``,
        and evaluates Kalico's exact analytical smoother integration on ``t_grid``.
        """
        t_arr = np.ascontiguousarray(np.asarray(t_grid, dtype=np.float64).ravel())
        x_arr = np.ascontiguousarray(np.asarray(x_raw, dtype=np.float64).ravel())
        if t_arr.shape != x_arr.shape:
            raise ValueError(
                f"t_grid and x_raw must have the same length ({t_arr.size} vs {x_arr.size})"
            )
        n_t = int(t_arr.size)
        if n_t == 0:
            return np.empty(0, dtype=np.float64)

        c_arr = _unnormalize_coeffs(coeffs, float(t_sm), normalized)
        out = np.empty(n_t, dtype=np.float64)
        dbl_p = ctypes.POINTER(ctypes.c_double)

        rc = self._lib.sil_smooth_sampled_profile(
            n_t,
            t_arr.ctypes.data_as(dbl_p),
            x_arr.ctypes.data_as(dbl_p),
            float(tol_mm),
            int(c_arr.size),
            c_arr.ctypes.data_as(dbl_p),
            float(t_sm),
            out.ctypes.data_as(dbl_p),
        )
        if rc != 0:
            raise RuntimeError(
                f"Kalico chelper C profile smoother failed (rc={rc}, n_coeffs={c_arr.size}, t_sm={t_sm})"
            )
        return out

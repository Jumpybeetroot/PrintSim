"""Dual-Board USB Jitter, Crystal Clock Drift & SPI Contention Co-Simulator.

Simulates two independent Ouroboros STM32H723 boards (Board A = Belt A,
Board B = Belt B) receiving `host_table` feedforward knots from a shared
Klipper/Kalico host over a stochastic USB hub.

When a local sibling Kalico checkout and `gcc` are available, each board runs
against Kalico's real compiled `src/tmc4671_sync.c` TIM6 C-ISR via
`CompiledSyncISR`. Because `CompiledSyncISR` holds module-global C state per
loaded shared library, Board A and Board B are replayed sequentially against
the exact same deterministic pre-generated host/USB-hub arrival schedule so
their C states never collide while still sharing hub contention and Linux
scheduling stalls. When Kalico/`gcc` is unavailable (e.g. portable CI), a
faithful pure-Python replica of `tmc4671_sync.c`'s 31-slot ring buffer,
midpoint linear interpolator, and 6-tick underrun ramp-down is used.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import random
import shutil
from typing import Any

import numpy as np

from .kalico_bridge import CompiledSyncISR

RING_BUFFER_CAPACITY: int = 31  # TMC_SYNC_FF_QUEUE_SIZE (32) - 1 free slot
UNDERRUN_RAMP_TICKS: int = 6  # TMC_SYNC_FF_UNDERRUN_RAMP_TICKS
MAX_GAP_TICKS: int = 16  # ff_table_max_gap_ticks in sil_reset
CLOCK_HZ: int = 480_000_000


def _default_kalico_sync_c(kalico_repo: str | pathlib.Path | None = None) -> pathlib.Path | None:
    """Locate `src/tmc4671_sync.c` in an explicit or sibling Kalico checkout."""
    if kalico_repo is not None:
        p = pathlib.Path(kalico_repo).expanduser().resolve() / "src" / "tmc4671_sync.c"
        return p if p.is_file() else None
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    p = repo_root.parent / "kalico" / "src" / "tmc4671_sync.c"
    return p if p.is_file() else None


def is_compiled_isr_available(kalico_repo: str | pathlib.Path | None = None) -> bool:
    """Return True if Kalico's `tmc4671_sync.c` and `gcc` are available locally."""
    return _default_kalico_sync_c(kalico_repo) is not None and shutil.which("gcc") is not None


class _PurePythonSyncISR:
    """Bit-faithful Python replica of `tmc4671_sync.c` feedforward-table ISR.

    Used only when Kalico's C source or `gcc` is not installed (portable CI).
    Mirrors the 32-element (31 usable slot) ring buffer, `t_eval = clk + rest/2`
    Q16 midpoint linear interpolation, `max_gap_ticks = 16`, and 6-tick smooth
    underrun ramp-down with zero shutdowns.
    """

    CLOCK_HZ = CLOCK_HZ

    def __init__(self) -> None:
        self._rest_ticks = self.CLOCK_HZ // 2000
        self._max_vel = 2_000_000
        self._max_trq = 2750
        self._reset_state()

    def _reset_state(self) -> None:
        self._q: list[list[tuple[int, int, int]]] = [[], []]
        self._vel_active = [False, False]
        self._trq_active = [False, False]
        self._last_vel = [0, 0]
        self._last_trq = [0, 0]
        self._ramp_rem = [0, 0]
        self._ramp_start_vel = [0, 0]
        self._ramp_start_trq = [0, 0]
        self._underruns = [0, 0]
        self._rejected = [0, 0]
        self._wr_vel = [0, 0]
        self._wr_trq = [0, 0]
        self._ff_writes = 0
        self._shutdowns = 0

    def reset(
        self,
        sync_rate_hz: int = 2000,
        max_vel: int = 2_000_000,
        max_trq_lsb: int = 2750,
    ) -> None:
        self._rest_ticks = self.CLOCK_HZ // (sync_rate_hz if sync_rate_hz > 0 else 1000)
        self._max_vel = max(0, min(1_000_000, int(max_vel)))
        self._max_trq = max(0, min(2750, int(max_trq_lsb)))
        self._reset_state()

    def queue_ff(self, motor: int, t_sec: float, vel_reg: int, torque_lsb: int) -> None:
        m = 1 if motor else 0
        q = self._q[m]
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        if len(q) >= RING_BUFFER_CAPACITY:
            self._rejected[m] += 1
            return
        if q and ((clk - q[-1][0]) & 0xFFFFFFFF) == 0:
            self._rejected[m] += 1
            return
        if q:
            diff = (clk - q[-1][0]) & 0xFFFFFFFF
            if diff >= 0x80000000:
                self._rejected[m] += 1
                return
        q.append((clk, int(vel_reg), int(torque_lsb)))

    def _step_motor(self, m: int, clk: int) -> None:
        t_eval = (clk + (self._rest_ticks // 2)) & 0xFFFFFFFF
        q = self._q[m]
        while len(q) >= 2:
            diff = (t_eval - q[1][0]) & 0xFFFFFFFF
            if diff >= 0x80000000:
                break
            q.pop(0)

        max_gap = MAX_GAP_TICKS * self._rest_ticks
        hit = False
        v = 0
        t = 0
        if q:
            c0, v0, t0 = q[0]
            off = (t_eval - c0) & 0xFFFFFFFF
            if off < 0x80000000:
                if len(q) >= 2:
                    c1, v1, t1 = q[1]
                    span = (c1 - c0) & 0xFFFFFFFF
                    if 0 < span <= max_gap:
                        frac_q16 = (off << 16) // span
                        v = v0 + (((v1 - v0) * frac_q16 + 32768) >> 16)
                        t = t0 + (((t1 - t0) * frac_q16 + 32768) >> 16)
                        hit = True
                if not hit:
                    if off <= self._rest_ticks:
                        v = v0
                        t = t0
                        hit = True
                    elif len(q) == 1 and off > max_gap:
                        q.clear()

        if hit:
            v = max(-self._max_vel, min(self._max_vel, v))
            t = max(-self._max_trq, min(self._max_trq, t))
            self._ramp_rem[m] = 0
            if not self._vel_active[m] or v != self._last_vel[m]:
                self._wr_vel[m] = v
                self._last_vel[m] = v
                self._vel_active[m] = True
                self._ff_writes += 1
            if not self._trq_active[m] or t != self._last_trq[m]:
                self._wr_trq[m] = t
                self._last_trq[m] = t
                self._trq_active[m] = True
                self._ff_writes += 1
        elif self._vel_active[m] or self._trq_active[m]:
            cur_v = self._last_vel[m]
            cur_t = self._last_trq[m]
            if cur_v == 0 and cur_t == 0:
                self._ramp_rem[m] = 0
                v_next = 0
                t_next = 0
                ramping = False
            else:
                if self._ramp_rem[m] == 0:
                    self._underruns[m] += 1
                    self._ramp_start_vel[m] = cur_v
                    self._ramp_start_trq[m] = cur_t
                    self._ramp_rem[m] = UNDERRUN_RAMP_TICKS
                self._ramp_rem[m] -= 1
                if self._ramp_rem[m] > 0:
                    # C integer division truncates toward zero
                    v_next = int(
                        (self._ramp_start_vel[m] * self._ramp_rem[m]) / UNDERRUN_RAMP_TICKS
                    )
                    t_next = int(
                        (self._ramp_start_trq[m] * self._ramp_rem[m]) / UNDERRUN_RAMP_TICKS
                    )
                    v_next = max(-self._max_vel, min(self._max_vel, v_next))
                    t_next = max(-self._max_trq, min(self._max_trq, t_next))
                    ramping = not (v_next == 0 and t_next == 0)
                else:
                    v_next = 0
                    t_next = 0
                    ramping = False
            if self._vel_active[m] and v_next != self._last_vel[m]:
                self._wr_vel[m] = v_next
                self._last_vel[m] = v_next
                self._ff_writes += 1
            if self._trq_active[m] and t_next != self._last_trq[m]:
                self._wr_trq[m] = t_next
                self._last_trq[m] = t_next
                self._ff_writes += 1
            if not ramping:
                self._last_vel[m] = 0
                self._last_trq[m] = 0
                self._vel_active[m] = False
                self._trq_active[m] = False

    def step(
        self,
        t_sec: float,
        pos_l: int = 0,
        pos_f: int = 0,
        mode_l: int = 3,
        mode_f: int = 3,
    ) -> dict[str, int]:
        clk = int(round(t_sec * self.CLOCK_HZ)) & 0xFFFFFFFF
        self._step_motor(0, clk)
        self._step_motor(1, clk)
        return {
            "vel_l": self._wr_vel[0],
            "vel_f": self._wr_vel[1],
            "trq_l": self._wr_trq[0],
            "trq_f": self._wr_trq[1],
            "ff_writes": self._ff_writes,
            "shutdowns": self._shutdowns,
            "underruns_l": self._underruns[0],
            "underruns_f": self._underruns[1],
        }


@dataclasses.dataclass(frozen=True)
class DualBoardConfig:
    """Configuration for Dual-Ouroboros USB jitter, clock drift & SPI co-simulation."""

    sync_rate_hz: int = 2000
    flow_depth: int = 20
    ring_capacity: int = RING_BUFFER_CAPACITY
    duration_s: float = 0.25
    seed: int = 42

    # Reference Dual-Ouroboros Trident 300 AWD Y-axis motion & electromechanical parameters
    accel_mm_s2: float = 50_000.0
    cruise_vel_mm_s: float = 500.0
    belt_freq_hz: float = 111.21
    belt_damping: float = 0.065
    pulley_radius_m: float = 0.0063662
    rotor_inertia_kg_m2: float = 8.2e-6
    load_mass_kg: float = 0.7167
    kt_peak_nm_per_a: float = 0.1556
    ma_per_lsb: float = 1.272
    vel_reg_per_mm_s: float = 1500.0
    encoder_counts_per_mm: float = 100.0  # Stock 1,000-line (4,000 cnt/rev / 40 mm/rev)

    # Stochastic USB hub & Linux scheduling jitter
    usb_base_latency_ms: float = 0.25
    usb_lognormal_sigma: float = 0.45
    usb_spike_prob: float = 0.02
    usb_spike_min_ms: float = 0.5
    usb_spike_max_ms: float = 4.0
    usb_batch_size: int = 2
    usb_hub_service_ms: float = 0.125
    host_poll_period_ms: float = 1.0
    explicit_stalls_ms: tuple[tuple[float, float], ...] = ()

    # Inter-board STM32H723 crystal clock drift & Klipper clocksync residual
    crystal_drift_a_ppm: float = 30.0
    crystal_drift_b_ppm: float = -25.0
    clock_sync_interval_s: float = 0.5
    clock_sync_jitter_us: float = 3.0
    initial_clock_offset_us: float = 0.0

    # SPI DMA contention (`kalico_spi_active` dropped TIM6 ticks)
    spi_contention_prob: float = 0.002

    # Backend selection
    kalico_repo: str | pathlib.Path | None = None
    use_compiled_isr: bool = True


@dataclasses.dataclass
class DualBoardResult:
    """Outputs of one Dual-Ouroboros streaming co-simulation run."""

    sync_rate_hz: int
    flow_depth: int
    duration_s: float
    total_ticks: int
    used_compiled_isr: bool

    # Underrun & safety counters
    underruns_a: int
    underruns_b: int
    total_underruns: int
    shutdowns_a: int
    shutdowns_b: int
    total_shutdowns: int
    rejected_knots_a: int
    rejected_knots_b: int

    # SPI contention & USB delivery telemetry
    spi_drops_a: int
    spi_drops_b: int
    usb_spikes_count: int
    max_usb_delay_ms: float
    p99_usb_delay_ms: float

    # Ring-buffer occupancy (% of 31 slots)
    peak_ring_slots_a: int
    peak_ring_slots_b: int
    peak_ring_occupancy_pct_a: float
    peak_ring_occupancy_pct_b: float
    peak_ring_occupancy_pct: float

    # Inter-board clock, torque, velocity & position skew
    max_clock_skew_us: float
    max_effective_skew_us: float
    max_torque_skew_ma: float
    max_vel_skew_mm_s: float
    max_pos_skew_um: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class JitterMatrixReport:
    """Sweep report across `(sync_rate_hz, flow_depth)` configurations."""

    sync_rates_hz: tuple[int, ...]
    flow_depths: tuple[int, ...]
    results: list[DualBoardResult]
    min_safe_flow_depth_by_rate: dict[int, int | None]
    recommended_sync_rate_hz: int | None
    recommended_flow_depth: int | None
    recommended_ring_occupancy_pct: float | None
    summary_markdown: str

    def get(self, sync_rate_hz: int, flow_depth: int) -> DualBoardResult:
        for r in self.results:
            if r.sync_rate_hz == sync_rate_hz and r.flow_depth == flow_depth:
                return r
        raise KeyError(f"No result for sync_rate_hz={sync_rate_hz}, flow_depth={flow_depth}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sync_rates_hz": list(self.sync_rates_hz),
            "flow_depths": list(self.flow_depths),
            "results": [r.to_dict() for r in self.results],
            "min_safe_flow_depth_by_rate": dict(self.min_safe_flow_depth_by_rate),
            "recommended_sync_rate_hz": self.recommended_sync_rate_hz,
            "recommended_flow_depth": self.recommended_flow_depth,
            "recommended_ring_occupancy_pct": self.recommended_ring_occupancy_pct,
            "summary_markdown": self.summary_markdown,
        }


def _synthesize_y_burst_knots(
    cfg: DualBoardConfig,
    t_base_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a smooth repeating CoreXY Y-axis burst with Kelvin-Voigt belt lead.

    Returns `(t_knot_s, vel_reg, torque_lsb, pos_counts)` arrays sampled at
    `cfg.sync_rate_hz` over `[t_base_s, t_base_s + cfg.duration_s]`.
    """
    dt = 1.0 / float(cfg.sync_rate_hz)
    n_knots = max(8, int(round(cfg.duration_s * cfg.sync_rate_hz)) + 2)
    t_rel = np.arange(n_knots, dtype=np.float64) * dt

    # Build a periodic trapezoidal acceleration profile (smoothed via a 0.60 T
    # raised-cosine bell) so both vel_ff and trq_ff are continuously active.
    v_max_m_s = cfg.cruise_vel_mm_s * 1e-3
    a_max_m_s2 = cfg.accel_mm_s2 * 1e-3
    t_ramp = max(0.004, v_max_m_s / max(a_max_m_s2, 1e-3))
    t_cruise = 0.014
    t_hold = 0.002
    half_period = 2.0 * t_ramp + t_cruise + t_hold
    full_period = 2.0 * half_period

    a_raw = np.zeros(n_knots, dtype=np.float64)
    for k, tr in enumerate(t_rel):
        phase = tr % full_period
        sign = 1.0 if phase < half_period else -1.0
        p = phase if phase < half_period else (phase - half_period)
        if p < t_ramp:
            a_raw[k] = sign * a_max_m_s2
        elif p < t_ramp + t_cruise:
            a_raw[k] = 0.0
        elif p < 2.0 * t_ramp + t_cruise:
            a_raw[k] = -sign * a_max_m_s2
        else:
            a_raw[k] = 0.0

    # Smooth with a 0.60 T flatness-style raised-cosine window
    t_win = 0.60 / max(cfg.belt_freq_hz, 10.0)
    win_len = max(3, int(round(t_win / dt)))
    if win_len % 2 == 0:
        win_len += 1
    u_win = np.linspace(0.0, 1.0, win_len)
    kernel = 0.5 * (1.0 - np.cos(2.0 * math.pi * u_win))
    kernel /= np.sum(kernel)
    a_load = np.convolve(a_raw, kernel, mode="same")

    # Integrate load velocity and position
    v_load = np.cumsum(a_load) * dt
    # Keep mean velocity centered near zero across full cycles
    v_load = np.clip(v_load, -1.15 * v_max_m_s, 1.15 * v_max_m_s)
    x_load = np.cumsum(v_load) * dt

    # Exact 1-pole causal Kelvin-Voigt belt stretch filter:
    # (2*zeta/omega_n) * du/dt + u = a_load / omega_n^2
    omega_n = 2.0 * math.pi * cfg.belt_freq_hz
    tau_kv = (2.0 * cfg.belt_damping) / omega_n
    alpha = dt / (tau_kv + dt)
    u_stretch = np.zeros(n_knots, dtype=np.float64)
    for k in range(1, n_knots):
        target_u = a_load[k] / (omega_n * omega_n)
        u_stretch[k] = u_stretch[k - 1] + alpha * (target_u - u_stretch[k - 1])

    x_mot = x_load + u_stretch
    v_mot = np.gradient(x_mot, dt)
    a_mot = np.gradient(v_mot, dt)

    # Two-mass torque feedforward per motor (4x AWD, 0.25 load share at center)
    r = cfg.pulley_radius_m
    tau_ff_nm = (cfg.rotor_inertia_kg_m2 * a_mot / r) + (0.25 * r * cfg.load_mass_kg * a_load)
    iq_peak_ma = (tau_ff_nm / cfg.kt_peak_nm_per_a) * 1000.0

    trq_lsb = np.clip(
        np.rint(iq_peak_ma / cfg.ma_per_lsb),
        -2750.0,
        2750.0,
    ).astype(np.int32)
    vel_reg = np.clip(
        np.rint((v_mot * 1000.0) * cfg.vel_reg_per_mm_s),
        -1_000_000.0,
        1_000_000.0,
    ).astype(np.int32)
    pos_counts = np.rint((x_mot * 1000.0) * cfg.encoder_counts_per_mm).astype(np.int64)

    return t_base_s + t_rel, vel_reg, trq_lsb, pos_counts


def _generate_usb_stall_timeline(
    cfg: DualBoardConfig,
    t_base_s: float,
) -> list[tuple[float, float]]:
    """Pre-generate host/USB-hub stall intervals `(t_start_s, t_end_s)`.

    Generated purely from `duration_s`, `host_poll_period_ms`, `usb_spike_*`,
    and `seed` — completely independent of `flow_depth` and `sync_rate_hz` —
    so sweeping `flow_depth` or `sync_rate_hz` faces the exact same USB stall
    sequence for apples-to-apples monotonic comparisons.
    """
    rng = random.Random(cfg.seed * 10007 + 17)
    stalls: list[tuple[float, float]] = []

    poll_dt = max(0.0005, cfg.host_poll_period_ms * 1e-3)
    if cfg.usb_spike_prob > 0.0 and cfg.usb_spike_max_ms > 0.0:
        t = t_base_s + poll_dt
        t_end_sim = t_base_s + cfg.duration_s
        while t < t_end_sim:
            if rng.random() < cfg.usb_spike_prob:
                dur_ms = rng.uniform(cfg.usb_spike_min_ms, cfg.usb_spike_max_ms)
                dur_s = dur_ms * 1e-3
                stalls.append((t, t + dur_s))
                t += dur_s + poll_dt
            else:
                t += poll_dt

    for t_rel_s, dur_ms in cfg.explicit_stalls_ms:
        if dur_ms > 0.0:
            t0 = t_base_s + float(t_rel_s)
            stalls.append((t0, t0 + float(dur_ms) * 1e-3))

    stalls.sort(key=lambda pair: pair[0])
    return stalls


def _stall_release_time(t_s: float, stalls: list[tuple[float, float]]) -> float:
    """If `t_s` falls inside any stall interval, push it to the stall end."""
    out = t_s
    for s0, s1 in stalls:
        if s0 <= out < s1:
            out = s1
        elif s0 > out:
            break
    return out


def _sample_usb_base_latency_s(cfg: DualBoardConfig, rng: random.Random) -> float:
    if cfg.usb_base_latency_ms <= 0.0:
        return 0.0
    if cfg.usb_lognormal_sigma <= 0.0:
        return cfg.usb_base_latency_ms * 1e-3
    return math.exp(math.log(cfg.usb_base_latency_ms) + rng.gauss(0.0, cfg.usb_lognormal_sigma)) * 1e-3


def _build_shared_hub_arrivals(
    cfg: DualBoardConfig,
    t_base_s: float,
    t_knots_s: np.ndarray,
    stalls: list[tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Simulate shared host + USB hub packet delivery for Board A and Board B.

    Returns `(arrival_a_s, arrival_b_s, max_delay_ms, p99_delay_ms)` where
    `arrival_a_s[i]` is the physical host time when knot `i` finishes arriving
    over USB on Board A (and similarly for Board B).
    """
    n_knots = len(t_knots_s)
    dt_knot = 1.0 / float(cfg.sync_rate_hz)
    flow_depth = max(1, min(cfg.ring_capacity, int(cfg.flow_depth)))
    batch_size = max(1, int(cfg.usb_batch_size))
    service_s = max(0.0, cfg.usb_hub_service_ms * 1e-3)
    poll_dt = max(0.00025, min(dt_knot, cfg.host_poll_period_ms * 1e-3))

    rng = random.Random(cfg.seed * 10007 + 91)

    arrival_a = np.zeros(n_knots, dtype=np.float64)
    arrival_b = np.zeros(n_knots, dtype=np.float64)
    delays_ms: list[float] = []

    # Pre-queue initial `flow_depth` knots before motion starts at `t_base_s`
    # (models Klipper's look-ahead pre-fill before print_time begins).
    pre_n = min(flow_depth, n_knots)
    for i in range(pre_n):
        arrival_a[i] = t_base_s - 1e-6
        arrival_b[i] = t_base_s - 1e-6

    next_idx = [pre_n, pre_n]
    arrivals = [arrival_a, arrival_b]
    prev_arrival = [t_base_s, t_base_s]
    hub_free_s = t_base_s

    t_host = t_base_s
    t_end = float(t_knots_s[-1]) + dt_knot
    while (next_idx[0] < n_knots or next_idx[1] < n_knots) and t_host <= t_end + 0.1:
        t_effective = _stall_release_time(t_host, stalls)
        # Round-robin across Board A and Board B so both share the same hub pipe
        sent_any = False
        for b in (0, 1):
            while next_idx[b] < n_knots:
                idx = next_idx[b]
                horizon_knots = (float(t_knots_s[idx]) - t_host) / dt_knot
                if horizon_knots > float(flow_depth):
                    break
                # Bundle up to `batch_size` knots that are due within the look-ahead window
                end_idx = min(n_knots, idx + batch_size)
                while end_idx > idx + 1:
                    if (float(t_knots_s[end_idx - 1]) - t_host) / dt_knot <= float(flow_depth):
                        break
                    end_idx -= 1

                tx_start = max(t_effective, hub_free_s)
                tx_start = _stall_release_time(tx_start, stalls)
                hub_free_s = tx_start + service_s
                lat_s = _sample_usb_base_latency_s(cfg, rng)
                arr_t = max(prev_arrival[b], hub_free_s + lat_s)
                prev_arrival[b] = arr_t

                delay_ms = max(0.0, (arr_t - t_host) * 1e3)
                delays_ms.append(delay_ms)
                for k in range(idx, end_idx):
                    arrivals[b][k] = arr_t
                next_idx[b] = end_idx
                sent_any = True
                # Interleave Board A and Board B packets on the shared USB hub
                break
        if not sent_any:
            t_host += poll_dt

    # Any trailing knots (if loop exited early) arrive at end
    for b in (0, 1):
        while next_idx[b] < n_knots:
            arrivals[b][next_idx[b]] = t_end + 0.1
            next_idx[b] += 1

    if delays_ms:
        arr_d = np.asarray(delays_ms, dtype=np.float64)
        max_delay_ms = float(np.max(arr_d))
        p99_delay_ms = float(np.percentile(arr_d, 99.0))
    else:
        max_delay_ms = 0.0
        p99_delay_ms = 0.0

    return arrival_a, arrival_b, max_delay_ms, p99_delay_ms


def _clock_error_series_s(
    t_rel_s: np.ndarray,
    drift_ppm: float,
    sync_interval_s: float,
    sync_jitter_us: float,
    initial_offset_us: float,
    seed: int,
) -> np.ndarray:
    """Compute per-tick MCU clock error `t_mcu - t_phys` in seconds.

    Models linear crystal frequency error (`drift_ppm`) reset at each Klipper
    `clocksync` resync interval, plus residual estimation noise (`sync_jitter_us`)
    and any static `initial_offset_us`.
    """
    n = len(t_rel_s)
    err = np.full(n, initial_offset_us * 1e-6, dtype=np.float64)
    interval = max(1e-3, float(sync_interval_s))
    if drift_ppm != 0.0:
        since_sync = np.mod(t_rel_s, interval)
        err += since_sync * (drift_ppm * 1e-6)
    if sync_jitter_us > 0.0:
        rng = random.Random(seed)
        # Piecewise-constant resync offset per clocksync interval + tiny micro-jitter
        n_intervals = int(math.floor(float(t_rel_s[-1]) / interval)) + 2
        sync_offsets = [rng.gauss(0.0, sync_jitter_us * 1e-6) for _ in range(n_intervals)]
        idx = np.floor(t_rel_s / interval).astype(np.int64)
        for k in range(n):
            err[k] += sync_offsets[int(idx[k])]
    return err


def _replay_single_board(
    isr: CompiledSyncISR | _PurePythonSyncISR,
    cfg: DualBoardConfig,
    t_ticks_s: np.ndarray,
    clock_err_s: np.ndarray,
    t_knots_s: np.ndarray,
    vel_knots: np.ndarray,
    trq_knots: np.ndarray,
    pos_counts: np.ndarray,
    arrival_s: np.ndarray,
    spi_drop_mask: np.ndarray,
) -> dict[str, Any]:
    """Replay one Ouroboros board's full timeline on an isolated ISR instance."""
    isr.reset(sync_rate_hz=cfg.sync_rate_hz, max_vel=1_000_000, max_trq_lsb=2750)

    n_ticks = len(t_ticks_s)
    n_knots = len(t_knots_s)
    dt_tick = 1.0 / float(cfg.sync_rate_hz)
    rest_ticks = CLOCK_HZ // cfg.sync_rate_hz
    max_gap_s = MAX_GAP_TICKS * dt_tick

    vel_out = np.zeros(n_ticks, dtype=np.int32)
    trq_out = np.zeros(n_ticks, dtype=np.int32)

    # Shadow ring queue (timestamps only) for exact slot-occupancy & rejection tracking
    shadow_q: list[float] = []
    peak_slots = 0
    rejected = 0
    knot_ptr = 0

    last_vel = 0
    last_trq = 0
    last_state: dict[str, int] = {
        "vel_l": 0,
        "vel_f": 0,
        "trq_l": 0,
        "trq_f": 0,
        "shutdowns": 0,
        "underruns_l": 0,
        "underruns_f": 0,
    }

    for k in range(n_ticks):
        t_phys = float(t_ticks_s[k])
        t_mcu = t_phys + float(clock_err_s[k])

        # Deliver every USB knot that has arrived at or before `t_phys`
        while knot_ptr < n_knots and float(arrival_s[knot_ptr]) <= t_phys:
            tk = float(t_knots_s[knot_ptr])
            vk = int(vel_knots[knot_ptr])
            qk = int(trq_knots[knot_ptr])
            if len(shadow_q) >= cfg.ring_capacity or (shadow_q and tk <= shadow_q[-1]):
                rejected += 1
            else:
                shadow_q.append(tk)
                if len(shadow_q) > peak_slots:
                    peak_slots = len(shadow_q)
            isr.queue_ff(0, tk, vk, qk)
            isr.queue_ff(1, tk, vk, qk)
            knot_ptr += 1

        if bool(spi_drop_mask[k]):
            # `kalico_spi_active == 1`: TIM6 ISR drops frame and returns early.
            # TMC4671 holds its previously written 0x67/0x65 register values.
            vel_out[k] = last_vel
            trq_out[k] = last_trq
            continue

        # Advance shadow queue head identically to `tmc4671_ff_table_step`
        t_eval = t_mcu + 0.5 * (rest_ticks / float(CLOCK_HZ))
        while len(shadow_q) >= 2 and t_eval >= shadow_q[1]:
            shadow_q.pop(0)
        if len(shadow_q) == 1 and (t_eval - shadow_q[0]) > max_gap_s:
            shadow_q.clear()

        pos_k = int(pos_counts[min(k, n_knots - 1)])
        last_state = isr.step(t_mcu, pos_l=pos_k, pos_f=pos_k, mode_l=3, mode_f=3)
        last_vel = int(last_state["vel_l"])
        last_trq = int(last_state["trq_l"])
        vel_out[k] = last_vel
        trq_out[k] = last_trq

    return {
        "vel": vel_out,
        "trq": trq_out,
        "underruns": int(last_state["underruns_l"]),
        "shutdowns": int(last_state["shutdowns"]),
        "peak_slots": int(peak_slots),
        "rejected": int(rejected),
        "spi_drops": int(np.sum(spi_drop_mask)),
    }


def simulate_dual_board_streaming(
    cfg: DualBoardConfig | None = None,
    *,
    compiled_isr: CompiledSyncISR | None = None,
) -> DualBoardResult:
    """Run one Dual-Ouroboros USB jitter, clock drift & SPI contention simulation.

    Args:
        cfg: Simulation configuration (`DualBoardConfig`).
        compiled_isr: Optional pre-loaded `CompiledSyncISR` instance to avoid
            re-hashing/re-loading the `.so` across parameter sweeps.
    """
    cfg = cfg or DualBoardConfig()
    if cfg.sync_rate_hz <= 0:
        raise ValueError(f"sync_rate_hz must be positive, got {cfg.sync_rate_hz}")
    if not (1 <= cfg.flow_depth <= cfg.ring_capacity):
        raise ValueError(
            f"flow_depth must be in [1, {cfg.ring_capacity}], got {cfg.flow_depth}"
        )

    # Start at t_base = 10 ms so all 480 MHz MCU timestamps stay well past
    # sil_reset's 2-tick warm-up and far below 32-bit wrap (~8.94 s).
    t_base_s = 0.010
    dt = 1.0 / float(cfg.sync_rate_hz)

    t_knots_s, vel_knots, trq_knots, pos_counts = _synthesize_y_burst_knots(cfg, t_base_s)
    n_ticks = max(4, int(round(cfg.duration_s * cfg.sync_rate_hz)))
    t_rel_s = np.arange(n_ticks, dtype=np.float64) * dt
    t_ticks_s = t_base_s + t_rel_s

    stalls = _generate_usb_stall_timeline(cfg, t_base_s)
    arrival_a, arrival_b, max_delay_ms, p99_delay_ms = _build_shared_hub_arrivals(
        cfg, t_base_s, t_knots_s, stalls
    )

    clock_err_a = _clock_error_series_s(
        t_rel_s,
        drift_ppm=cfg.crystal_drift_a_ppm,
        sync_interval_s=cfg.clock_sync_interval_s,
        sync_jitter_us=cfg.clock_sync_jitter_us,
        initial_offset_us=0.0,
        seed=cfg.seed * 31 + 1,
    )
    clock_err_b = _clock_error_series_s(
        t_rel_s,
        drift_ppm=cfg.crystal_drift_b_ppm,
        sync_interval_s=cfg.clock_sync_interval_s,
        sync_jitter_us=cfg.clock_sync_jitter_us,
        initial_offset_us=cfg.initial_clock_offset_us,
        seed=cfg.seed * 31 + 2,
    )

    # Independent per-board SPI DMA contention masks
    rng_spi_a = random.Random(cfg.seed * 131 + 3)
    rng_spi_b = random.Random(cfg.seed * 131 + 4)
    if cfg.spi_contention_prob > 0.0:
        spi_drop_a = np.fromiter(
            (rng_spi_a.random() < cfg.spi_contention_prob for _ in range(n_ticks)),
            dtype=bool,
            count=n_ticks,
        )
        spi_drop_b = np.fromiter(
            (rng_spi_b.random() < cfg.spi_contention_prob for _ in range(n_ticks)),
            dtype=bool,
            count=n_ticks,
        )
    else:
        spi_drop_a = np.zeros(n_ticks, dtype=bool)
        spi_drop_b = np.zeros(n_ticks, dtype=bool)

    isr: CompiledSyncISR | _PurePythonSyncISR
    used_compiled = False
    if compiled_isr is not None:
        isr = compiled_isr
        used_compiled = True
    elif cfg.use_compiled_isr and is_compiled_isr_available(cfg.kalico_repo):
        sync_c = _default_kalico_sync_c(cfg.kalico_repo)
        assert sync_c is not None
        isr = CompiledSyncISR(sync_c)
        used_compiled = True
    else:
        isr = _PurePythonSyncISR()
        used_compiled = False

    # Sequential deterministic replay on the same shared-hub arrival schedule:
    # 100% isolated C-ISR state between Board A and Board B.
    res_a = _replay_single_board(
        isr,
        cfg,
        t_ticks_s,
        clock_err_a,
        t_knots_s,
        vel_knots,
        trq_knots,
        pos_counts,
        arrival_a,
        spi_drop_a,
    )
    res_b = _replay_single_board(
        isr,
        cfg,
        t_ticks_s,
        clock_err_b,
        t_knots_s,
        vel_knots,
        trq_knots,
        pos_counts,
        arrival_b,
        spi_drop_b,
    )

    # Inter-board skew metrics
    max_clock_skew_us = float(np.max(np.abs(clock_err_a - clock_err_b)) * 1e6)

    vel_diff_mm_s = (res_a["vel"].astype(np.float64) - res_b["vel"].astype(np.float64)) / max(
        cfg.vel_reg_per_mm_s, 1e-6
    )
    trq_diff_ma = (
        res_a["trq"].astype(np.float64) - res_b["trq"].astype(np.float64)
    ) * cfg.ma_per_lsb

    max_vel_skew_mm_s = float(np.max(np.abs(vel_diff_mm_s)))
    max_torque_skew_ma = float(np.max(np.abs(trq_diff_ma)))

    # Equivalent geometric position skew (µm): max of integrated velocity
    # divergence and pure clock-skew geometric shift (v_cruise * dt_skew).
    pos_err_int_um = np.cumsum(vel_diff_mm_s) * dt * 1000.0
    pos_skew_from_vel_um = float(np.max(np.abs(pos_err_int_um)))
    pos_skew_from_clock_um = max_clock_skew_us * cfg.cruise_vel_mm_s * 1e-3
    max_pos_skew_um = max(pos_skew_from_vel_um, pos_skew_from_clock_um)

    # Effective timing skew (µs): accounts for clock skew + any 1-tick SPI drop
    # or underrun divergence converted via `v_skew / a_max`.
    vel_equiv_skew_us = (max_vel_skew_mm_s / max(cfg.accel_mm_s2, 1.0)) * 1e6
    max_effective_skew_us = max(max_clock_skew_us, vel_equiv_skew_us)

    occ_a = 100.0 * float(res_a["peak_slots"]) / float(cfg.ring_capacity)
    occ_b = 100.0 * float(res_b["peak_slots"]) / float(cfg.ring_capacity)

    return DualBoardResult(
        sync_rate_hz=cfg.sync_rate_hz,
        flow_depth=cfg.flow_depth,
        duration_s=cfg.duration_s,
        total_ticks=n_ticks,
        used_compiled_isr=used_compiled,
        underruns_a=res_a["underruns"],
        underruns_b=res_b["underruns"],
        total_underruns=res_a["underruns"] + res_b["underruns"],
        shutdowns_a=res_a["shutdowns"],
        shutdowns_b=res_b["shutdowns"],
        total_shutdowns=res_a["shutdowns"] + res_b["shutdowns"],
        rejected_knots_a=res_a["rejected"],
        rejected_knots_b=res_b["rejected"],
        spi_drops_a=res_a["spi_drops"],
        spi_drops_b=res_b["spi_drops"],
        usb_spikes_count=len(stalls),
        max_usb_delay_ms=max_delay_ms,
        p99_usb_delay_ms=p99_delay_ms,
        peak_ring_slots_a=res_a["peak_slots"],
        peak_ring_slots_b=res_b["peak_slots"],
        peak_ring_occupancy_pct_a=occ_a,
        peak_ring_occupancy_pct_b=occ_b,
        peak_ring_occupancy_pct=max(occ_a, occ_b),
        max_clock_skew_us=max_clock_skew_us,
        max_effective_skew_us=max_effective_skew_us,
        max_torque_skew_ma=max_torque_skew_ma,
        max_vel_skew_mm_s=max_vel_skew_mm_s,
        max_pos_skew_um=max_pos_skew_um,
    )


def sweep_usb_jitter_matrix(
    base_config: DualBoardConfig | None = None,
    *,
    sync_rates_hz: tuple[int, ...] = (1000, 2000),
    flow_depths: tuple[int, ...] = (6, 12, 20, 28),
) -> JitterMatrixReport:
    """Sweep `(sync_rate_hz, flow_depth)` over a realistic Pi + USB hub jitter profile.

    Reuses a single compiled `CompiledSyncISR` across all matrix cells when
    Kalico + `gcc` are available, and recommends the minimum safe `flow_depth`
    and `sync_rate_hz` achieving zero underruns and zero ring-buffer overflows.
    """
    base = base_config or DualBoardConfig()

    shared_isr: CompiledSyncISR | None = None
    if base.use_compiled_isr and is_compiled_isr_available(base.kalico_repo):
        sync_c = _default_kalico_sync_c(base.kalico_repo)
        assert sync_c is not None
        shared_isr = CompiledSyncISR(sync_c)

    results: list[DualBoardResult] = []
    for rate in sync_rates_hz:
        for depth in flow_depths:
            cell_cfg = dataclasses.replace(base, sync_rate_hz=int(rate), flow_depth=int(depth))
            results.append(simulate_dual_board_streaming(cell_cfg, compiled_isr=shared_isr))

    min_safe_by_rate: dict[int, int | None] = {}
    for rate in sync_rates_hz:
        safe_cells = [
            r
            for r in results
            if r.sync_rate_hz == rate
            and r.total_underruns == 0
            and r.total_shutdowns == 0
            and (r.rejected_knots_a + r.rejected_knots_b) == 0
            and r.peak_ring_occupancy_pct <= 95.0
        ]
        min_safe_by_rate[int(rate)] = (
            min(c.flow_depth for c in safe_cells) if safe_cells else None
        )

    # Recommendation policy: prefer highest sync_rate_hz that achieves zero
    # underruns with headroom (<= 85% ring occupancy if possible, else <= 95%),
    # using the minimum safe flow_depth at that rate.
    rec_rate: int | None = None
    rec_depth: int | None = None
    rec_occ: float | None = None

    candidates = [
        r
        for r in results
        if r.total_underruns == 0
        and r.total_shutdowns == 0
        and (r.rejected_knots_a + r.rejected_knots_b) == 0
        and r.peak_ring_occupancy_pct <= 95.0
    ]
    if candidates:
        headroom_candidates = [c for c in candidates if c.peak_ring_occupancy_pct <= 85.0]
        pool = headroom_candidates if headroom_candidates else candidates
        # Sort by highest sync_rate_hz first (finer interpolation), then smallest flow_depth
        best = sorted(pool, key=lambda c: (-c.sync_rate_hz, c.flow_depth))[0]
        rec_rate = best.sync_rate_hz
        rec_depth = best.flow_depth
        rec_occ = best.peak_ring_occupancy_pct

    lines = [
        "| Sync Rate (Hz) | `FLOW_DEPTH` | Look-Ahead (ms) | Underruns (A / B) | Shutdowns | Peak Ring (% of 31) | Max Clock Skew (µs) | Max Torque Skew (mA) | Max Pos Skew (µm) |",
        "|---:|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lookahead_ms = 1000.0 * r.flow_depth / float(r.sync_rate_hz)
        lines.append(
            f"| `{r.sync_rate_hz}` | `{r.flow_depth}` | `{lookahead_ms:.1f}` | "
            f"`{r.underruns_a} / {r.underruns_b}` | `{r.total_shutdowns}` | "
            f"`{r.peak_ring_occupancy_pct:.1f}%` ({max(r.peak_ring_slots_a, r.peak_ring_slots_b)}/31) | "
            f"`{r.max_clock_skew_us:.1f}` | `{r.max_torque_skew_ma:.1f}` | `{r.max_pos_skew_um:.1f}` |"
        )
    if rec_rate is not None and rec_depth is not None and rec_occ is not None:
        lines.append("")
        lines.append(
            f"**Recommended minimum safe config:** `sync_rate_hz = {rec_rate}`, "
            f"`flow_depth = {rec_depth}` (peak ring occupancy `{rec_occ:.1f}%` of 31 slots, `0` underruns)."
        )
    else:
        lines.append("")
        lines.append(
            "**Warning:** No swept `(sync_rate_hz, flow_depth)` achieved zero underruns under this USB stall profile."
        )

    return JitterMatrixReport(
        sync_rates_hz=tuple(int(r) for r in sync_rates_hz),
        flow_depths=tuple(int(d) for d in flow_depths),
        results=results,
        min_safe_flow_depth_by_rate=min_safe_by_rate,
        recommended_sync_rate_hz=rec_rate,
        recommended_flow_depth=rec_depth,
        recommended_ring_occupancy_pct=rec_occ,
        summary_markdown="\n".join(lines),
    )


__all__ = [
    "DualBoardConfig",
    "DualBoardResult",
    "JitterMatrixReport",
    "RING_BUFFER_CAPACITY",
    "is_compiled_isr_available",
    "simulate_dual_board_streaming",
    "sweep_usb_jitter_matrix",
]

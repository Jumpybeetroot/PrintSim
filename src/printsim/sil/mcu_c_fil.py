"""Real MCU C-Core Firmware-in-the-Loop (FIL) & Multi-MCU / CAN-FD Fault Harness.

Compiles and executes Kalico's **real MCU C firmware core** (``src/sched.c``,
``src/stepper.c``, ``src/trsync.c``, ``src/endstop.c``, ``src/spicmds.c``,
``src/adccmds.c``, ``src/pwmcmds.c``, ``src/tmc4671_sync.c``, linked with
``src/simulator/*``) as a native binary in deterministic virtual-clock lockstep.

Provides:
1. **Cached Native Simulator MCU Builder** (``build_simulator_mcu``):
   - Builds Kalico's real ``MACH_SIMU`` firmware binary (with STM32H7 TIM6
     emulation for ``tmc4671_sync.c``) cleanly on macOS (Apple Clang Mach-O)
     and Linux (GCC ELF) into an isolated build cache without modifying the
     user's ``kalico/.config`` or ``kalico/out/``.
2. **Binary ``msgproto`` Lockstep Driver** (``SimulatorMCU``):
   - Feeds real framed binary Kalico ``msgproto`` packets (CRC-16-CCITT,
     sequence numbers, ``0x7E`` sync bytes) into the live simulator MCU over
     sandbox-safe pipes (or Unix socket / PTY), steps the deterministic virtual
     clock, and extracts real ``stepper.c`` step timings, ``trsync`` triggers,
     ADC/PWM state, SPI transfers, and TIM6 ISR telemetry.
3. **Multi-MCU & Transport Fault Injection Harness**:
   - ``run_stepper_trsync_fil``: real ``stepper.c`` step-edge extraction +
     ``endstop.c``/``trsync.c`` mid-move trigger halt verification.
   - ``run_multi_mcu_clock_skew_fault``: dual-MCU (mainboard + toolhead) clock
     skew & host scheduling stalls reproducing real ``sched.c``
     ``"Timer too close"`` shutdowns and real ``trsync.c`` ``TRSYNC_TIMEOUT``.
   - ``run_canfd_transport_fault``: EBB36/SB2209 CAN-FD transport model with
     frame drops, arbitration bursts, CRC corruption, ``command.c`` sequence
     retransmit recovery, blackout ``TRSYNC_TIMEOUT``, and ``adccmds.c``
     ``"ADC out of range"`` shutdown.
   - ``run_tmc4671_tim6_overlap_fil``: executes real ``src/tmc4671_sync.c``
     ``TIM6_DAC_IRQHandler()`` inside the simulator MCU binary to verify
     mode-second gate, position mirroring, ``kalico_spi_active`` overlap
     overrun counting, ``pause``/``resume`` serialization, and following-error
     E-stop shutdown.
4. **Optional Renode / ARM STM32H723 Verification Hook**:
   - Generates STM32H723ZG Renode ``.repl``/``.resc`` scripts and probes local
     ``renode`` / ``arm-none-eabi-gcc`` availability cleanly without failing
     when optional ARM emulation tools are not installed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import os
import pathlib
import select
import shutil
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any

# ---------------------------------------------------------------------------
# Protocol & Hardware Constants
# ---------------------------------------------------------------------------

DEFAULT_SIM_CLOCK_HZ: int = 20_000_000
STM32H723_CLOCK_HZ: int = 480_000_000

MSG_MIN: int = 5
MSG_MAX: int = 64
MSG_DEST: int = 0x10
MSG_SEQ_MASK: int = 0x0F
MSG_SYNC: int = 0x7E

# Klipper trsync trigger reasons (klippy/mcu.py)
TRSYNC_REASON_ENDSTOP_HIT: int = 1
TRSYNC_REASON_COMMS_TIMEOUT: int = 2
TRSYNC_REASON_HOST_REQUEST: int = 3
TRSYNC_REASON_PAST_END_TIME: int = 4

# TMC4671 registers exercised by src/tmc4671_sync.c
TMC4671_REG_CHIPINFO_DATA: int = 0x00
TMC4671_REG_MOTOR_TYPE_N_POLE_PAIRS: int = 0x1B
TMC4671_REG_MODE_RAMP_MODE_MOTION: int = 0x63
TMC4671_REG_PID_TORQUE_FLUX_TARGET: int = 0x64
TMC4671_REG_PID_TORQUE_FLUX_OFFSET: int = 0x65
TMC4671_REG_PID_VELOCITY_OFFSET: int = 0x67
TMC4671_REG_PID_POSITION_TARGET: int = 0x68
TMC4671_REG_PID_POSITION_ACTUAL: int = 0x6B


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SimulatorBuildArtifact:
    """Compiled native Kalico host-simulator MCU binary and protocol dictionary."""

    binary_path: pathlib.Path
    dict_path: pathlib.Path
    kalico_repo: pathlib.Path
    clock_freq_hz: int
    enable_tim6_emu: bool
    cache_key: str
    cached: bool
    compiler_warnings: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class StepResult:
    """Result of advancing the simulator virtual clock in lockstep."""

    clock: int
    timers_dispatched: int
    tim6_irqs: int
    shutdown_hit: bool


@dataclasses.dataclass(frozen=True)
class McuStats:
    """Snapshot of simulator MCU runtime counters from sideband STATS."""

    clock: int
    is_shutdown: bool
    timers_dispatched: int
    step_toggles: int
    spi_transfers: int
    tim6_enabled: bool
    tim6_period_us: int
    tim6_irqs: int
    tim6_overlaps: int


@dataclasses.dataclass(frozen=True)
class HardwareEvent:
    """Single timestamped hardware event emitted by the simulator MCU."""

    clock: int
    kind: str
    pin: int
    aux: int
    value: int
    data_hex: str


@dataclasses.dataclass(frozen=True)
class StepEdgeEvent:
    """Extracted real ``stepper.c`` step-pin edge with direction and interval."""

    clock: int
    pin: int
    level: int
    direction: int
    interval_ticks: int
    cumulative_steps: int


@dataclasses.dataclass(frozen=True)
class StepperTrsyncFilResult:
    """Verification report for real ``stepper.c`` + ``endstop.c`` + ``trsync.c``."""

    clock_freq_hz: int
    step_edges: tuple[StepEdgeEvent, ...]
    expected_steps_before_trigger: int
    observed_steps_before_trigger: int
    observed_steps_after_trigger: int
    stepper_reported_position: int
    trsync_triggered: bool
    trsync_reason: int
    mean_interval_ticks: float
    max_interval_error_ticks: int
    passed: bool


@dataclasses.dataclass(frozen=True)
class MultiMcuSkewFaultResult:
    """Report from multi-MCU clock-skew & host-stall fault reproduction."""

    main_clock_hz: int
    toolhead_clock_hz: int
    injected_skew_ppm: float
    initial_offset_ticks: int
    measured_clock_delta_ticks: int
    timer_too_close_triggered: bool
    timer_too_close_reason: str
    trsync_timeout_triggered: bool
    trsync_timeout_reason: int
    passed: bool


@dataclasses.dataclass(frozen=True)
class CanFdFaultProfile:
    """Transport profile modeling a CAN-FD / CAN toolhead link (EBB36 / SB2209)."""

    board_model: str = "BTT_EBB36_CAN_FD"
    bitrate_bps: int = 1_000_000
    data_bitrate_bps: int = 5_000_000
    frame_payload_bytes: int = 64
    base_latency_us: int = 120
    arbitration_burst_us: int = 1_500
    drop_frame_indices: tuple[int, ...] = (1, 3)
    corrupt_crc_indices: tuple[int, ...] = (2,)
    blackout_duration_ms: float = 35.0
    trsync_timeout_ms: float = 25.0


@dataclasses.dataclass(frozen=True)
class CanFdFaultResult:
    """Report from CAN-FD transport fault injection against a real simulator MCU."""

    board_model: str
    frames_attempted: int
    frames_dropped: int
    frames_corrupted: int
    retransmits_recovered: int
    max_arbitration_delay_us: int
    recovered_cleanly_after_drops: bool
    blackout_triggered_trsync_timeout: bool
    blackout_trsync_reason: int
    adc_fault_triggered_shutdown: bool
    adc_fault_reason: str
    passed: bool


@dataclasses.dataclass(frozen=True)
class Tim6OverlapFilResult:
    """Report from executing real ``tmc4671_sync.c`` ``TIM6_DAC_IRQHandler`` in FIL."""

    sync_rate_hz: int
    clean_cycle_count: int
    clean_overrun_count: int
    follower_mirrored_target: int
    expected_mirrored_target: int
    overlap_overrun_count: int
    overlap_tim6_telemetry_count: int
    paused_count: int
    pause_prevented_new_overruns: bool
    estop_triggered: bool
    estop_reason: str
    tim6_stopped_after_estop: bool
    passed: bool


@dataclasses.dataclass(frozen=True)
class RenodeToolchainStatus:
    """Availability status of optional Renode / ARM Cortex-M7 verification tools."""

    renode_path: str | None
    arm_gcc_path: str | None
    arm_objcopy_path: str | None
    available: bool
    skipped_reason: str | None


@dataclasses.dataclass(frozen=True)
class RenodeConfigBundle:
    """Generated Renode STM32H723ZG verification platform & script files."""

    repl_path: pathlib.Path
    resc_path: pathlib.Path
    clock_hz: int
    tim6_rate_hz: int
    toolchain: RenodeToolchainStatus


# ---------------------------------------------------------------------------
# OSError-Safe Kalico Discovery & msgproto Loading
# ---------------------------------------------------------------------------


def _safe_is_file(path: pathlib.Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_dir(path: pathlib.Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def locate_kalico_repo(kalico_repo: str | pathlib.Path | None = None) -> pathlib.Path | None:
    """Locate a readable local Kalico checkout with ``src/simulator/main.c``."""
    candidates: list[pathlib.Path] = []
    if kalico_repo is not None:
        candidates.append(pathlib.Path(kalico_repo).expanduser())
    env_repo = os.environ.get("PRINTSIM_KALICO_REPO")
    if env_repo:
        candidates.append(pathlib.Path(env_repo).expanduser())
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    candidates.append(repo_root.parent / "kalico")

    for cand in (candidates[:1] if kalico_repo is not None else candidates):
        if (
            _safe_is_dir(cand)
            and _safe_is_file(cand / "src" / "simulator" / "main.c")
            and _safe_is_file(cand / "src" / "sched.c")
        ):
            try:
                return cand.resolve()
            except OSError:
                return cand
    return None


def is_kalico_simulator_available(kalico_repo: str | pathlib.Path | None = None) -> bool:
    """Return True if Kalico simulator C sources, ``make``, and a C compiler are usable."""
    if shutil.which("make") is None:
        return False
    if shutil.which("gcc") is None and shutil.which("cc") is None:
        return False
    return locate_kalico_repo(kalico_repo) is not None


def _load_msgproto_module(kalico_repo: pathlib.Path) -> Any:
    """Load Kalico's real ``klippy/msgproto.py`` without mutating ``sys.path``."""
    mp_path = kalico_repo / "klippy" / "msgproto.py"
    if not _safe_is_file(mp_path):
        raise FileNotFoundError(f"Kalico msgproto.py not found at {mp_path}")
    identity = hashlib.sha256(os.fsencode(mp_path.resolve()) + mp_path.read_bytes())
    mod_name = "_printsim_kalico_msgproto_" + identity.hexdigest()
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(mod_name, mp_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {mp_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def encode_msgproto_frame(
    msgproto_mod: Any, seq: int, payload: list[int] | bytes | bytearray
) -> bytes:
    """Wrap an encoded ``msgproto`` payload with length, sequence, CRC-16, and ``0x7E``."""
    raw = bytearray(payload)
    msglen = MSG_MIN + len(raw)
    if msglen > MSG_MAX:
        raise ValueError(f"msgproto payload too large ({len(raw)} bytes, max {MSG_MAX - MSG_MIN})")
    seq_byte = (seq & MSG_SEQ_MASK) | MSG_DEST
    frame = bytearray([msglen, seq_byte])
    frame.extend(raw)
    crc = msgproto_mod.crc16_ccitt(frame)
    frame.extend(crc)
    frame.append(MSG_SYNC)
    return bytes(frame)


# ---------------------------------------------------------------------------
# Cached Native Simulator MCU Builder
# ---------------------------------------------------------------------------


def _compute_source_fingerprint(
    kalico_repo: pathlib.Path, clock_freq_hz: int, enable_tim6_emu: bool
) -> str:
    h = hashlib.sha256()
    h.update(f"clock={clock_freq_hz};tim6={int(enable_tim6_emu)};plat={sys.platform}".encode())
    # Include the checkout, full source/header tree, generator inputs and
    # toolchain. A cached dictionary must describe the exact binary beside it.
    h.update(os.fsencode(kalico_repo.resolve()))
    for key in ("CC", "CFLAGS", "CPPFLAGS", "LDFLAGS", "CROSS_COMPILE"):
        h.update(f"{key}={os.environ.get(key, '')}\0".encode())
    for tool in ("cc", "gcc", "make"):
        exe = shutil.which(tool)
        if exe:
            h.update(os.fsencode(exe))
            h.update(subprocess.check_output([exe, "--version"], timeout=10))
    paths = [kalico_repo / "Makefile", kalico_repo / "klippy/msgproto.py"]
    for folder in ("src", "scripts", "lib/kconfig"):
        paths.extend(p for p in (kalico_repo / folder).rglob("*")
                     if p.suffix in (".c", ".h", ".S", ".py", ".sh", ".ld", ".mk")
                     or p.name in ("Makefile", "Kconfig"))
    for p in sorted(paths):
        if _safe_is_file(p):
            h.update(os.fsencode(p.relative_to(kalico_repo)) + b"\0")
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()[:16]


def build_simulator_mcu(
    kalico_repo: str | pathlib.Path | None = None,
    build_dir: str | pathlib.Path | None = None,
    clock_freq_hz: int = DEFAULT_SIM_CLOCK_HZ,
    enable_tim6_emu: bool = True,
    force_rebuild: bool = False,
) -> SimulatorBuildArtifact:
    """Compile Kalico's real host-simulator MCU binary (``MACH_SIMU``) cleanly."""
    repo = locate_kalico_repo(kalico_repo)
    if repo is None:
        raise FileNotFoundError(
            "Kalico repository with src/simulator/ not found. "
            "Pass kalico_repo=... or set PRINTSIM_KALICO_REPO."
        )

    cache_key = _compute_source_fingerprint(repo, clock_freq_hz, enable_tim6_emu)
    parent = pathlib.Path(build_dir or tempfile.gettempdir()).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    # Publish an immutable generation through an atomic manifest. Neither
    # rebuilds nor failed compiles may delete a caller-owned directory.
    manifest = parent / f"printsim-fil-{cache_key}.json"
    # Serialize check/publish for the same key across test workers. Keep
    # the lock inode stable while readers hold previously returned paths.
    import fcntl

    with manifest.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _load_or_build(repo, parent, manifest, cache_key, clock_freq_hz,
                              enable_tim6_emu, force_rebuild)


def _load_or_build(
    repo: pathlib.Path, parent: pathlib.Path, manifest: pathlib.Path,
    cache_key: str, clock_freq_hz: int, enable_tim6_emu: bool, force_rebuild: bool,
) -> SimulatorBuildArtifact:
    if not force_rebuild:
        try:
            record = json.loads(manifest.read_text())
            name = record["directory"]
            if not isinstance(name, str) or pathlib.Path(name).name != name or not name.startswith(f"fil-{cache_key}-"):
                raise ValueError("Invalid build generation")
            cached = parent / name / "out"
            binary, dictionary = cached / "klipper.elf", cached / "klipper.dict"
            if (record["key"] == cache_key and os.access(binary, os.X_OK)
                    and all(hashlib.sha256(p.read_bytes()).hexdigest() == record[p.name]
                            for p in (binary, dictionary))):
                return SimulatorBuildArtifact(
                    binary_path=binary, dict_path=dictionary, kalico_repo=repo,
                    clock_freq_hz=clock_freq_hz, enable_tim6_emu=enable_tim6_emu,
                    cache_key=cache_key, cached=True,
                )
        except (OSError, KeyError, TypeError, ValueError):
            pass

    root = pathlib.Path(tempfile.mkdtemp(prefix=f"fil-{cache_key}-", dir=parent))
    try:
        artifact = _compile_simulator(repo, root, clock_freq_hz, enable_tim6_emu, cache_key)
        record = {"key": cache_key, "directory": root.name}
        for file in (artifact.binary_path, artifact.dict_path):
            record[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        pending = root / "manifest.json"
        pending.write_text(json.dumps(record))
        pending.replace(manifest)
        return artifact
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise


def _compile_simulator(repo: pathlib.Path, root: pathlib.Path, clock_freq_hz: int,
                       enable_tim6_emu: bool, cache_key: str) -> SimulatorBuildArtifact:
    out_dir = root / "out"
    cfg_path = root / "sim.config"
    bin_path = out_dir / "klipper.elf"
    dict_path = out_dir / "klipper.dict"

    cfg_lines = [
        "CONFIG_LOW_LEVEL_OPTIONS=y",
        "CONFIG_MACH_SIMU=y",
        f"CONFIG_CLOCK_FREQ={int(clock_freq_hz)}",
        f"CONFIG_SIMULATOR_TIM6_EMU={'y' if enable_tim6_emu else 'n'}",
    ]
    cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

    # Step 1: Resolve full Kconfig defaults (without polluting repo .config)
    olddef = subprocess.run(
        [
            "make",
            f"KCONFIG_CONFIG={cfg_path}",
            f"OUT={out_dir}/",
            "olddefconfig",
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if olddef.returncode != 0:
        raise RuntimeError(
            f"Kalico simulator olddefconfig failed (rc={olddef.returncode}):\n"
            f"{olddef.stdout}\n{olddef.stderr}"
        )

    # Clear bootstrap out/ created prior to CONFIG_BOARD_DIRECTORY resolution
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)

    # Step 2: Compile & link full simulator MCU firmware binary
    build = subprocess.run(
        [
            "make",
            f"KCONFIG_CONFIG={cfg_path}",
            f"OUT={out_dir}/",
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if build.returncode != 0 or not _safe_is_file(bin_path) or not _safe_is_file(dict_path):
        raise RuntimeError(
            f"Kalico simulator build failed (rc={build.returncode}):\n"
            f"{build.stdout}\n{build.stderr}"
        )

    warnings = tuple(
        line.strip()
        for line in (build.stdout + "\n" + build.stderr).splitlines()
        if "warning:" in line
    )

    return SimulatorBuildArtifact(
        binary_path=bin_path,
        dict_path=dict_path,
        kalico_repo=repo,
        clock_freq_hz=clock_freq_hz,
        enable_tim6_emu=enable_tim6_emu,
        cache_key=cache_key,
        cached=False,
        compiler_warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Lockstep Real-Binary Simulator MCU Client
# ---------------------------------------------------------------------------


class SimulatorMCU:
    """Interactive lockstep FIL driver for a running Kalico simulator MCU binary."""

    def __init__(
        self,
        artifact: SimulatorBuildArtifact,
        *,
        clock_mode: str = "lockstep",
        initial_clock: int = 0,
        event_log_path: str | pathlib.Path | None = None,
        extra_args: tuple[str, ...] = (),
        name: str = "mcu",
    ) -> None:
        self.artifact = artifact
        self.name = name
        self.clock_mode = clock_mode
        self.clock_freq_hz = artifact.clock_freq_hz
        self._mp_mod = _load_msgproto_module(artifact.kalico_repo)
        self.mp = self._mp_mod.MessageParser()
        self.mp.process_identify(artifact.dict_path.read_bytes(), decompress=False)

        self._tx_seq: int = MSG_DEST
        self._rx_buf = bytearray()
        self._pending_msgs: list[dict[str, Any]] = []
        self._shutdown_msg: dict[str, Any] | None = None
        self._ack_seqs: list[int] = []
        self._closed = False

        # Sandbox-safe bidirectional control pipes
        c2m_r, c2m_w = os.pipe()
        m2c_r, m2c_w = os.pipe()
        self._ctrl_w_fd = c2m_w
        self._ctrl_r_fd = m2c_r

        cmd = [
            str(artifact.binary_path),
            f"--virtual-clock={clock_mode}",
            "--control-fd",
            f"{c2m_r},{m2c_w}",
        ]
        if initial_clock:
            cmd.extend(["--initial-clock", str(int(initial_clock))])
        if event_log_path is not None:
            cmd.extend(["--event-log", str(event_log_path)])
        cmd.extend(extra_args)

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                pass_fds=(c2m_r, m2c_w),
            )
        finally:
            os.close(c2m_r)
            os.close(m2c_w)

        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        os.set_blocking(self._proc.stdout.fileno(), False)

        # Verify sideband control responsiveness & drain initial "starting" packet
        pong = self._ctrl_cmd("PING")
        if pong != "OK PONG":
            self.close()
            raise RuntimeError(f"[{self.name}] Simulator control PING failed: {pong!r}")
        self.recv_messages(timeout_s=0.15, expected_name="starting")

    def __enter__(self) -> SimulatorMCU:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def is_shutdown(self) -> bool:
        return self._shutdown_msg is not None

    @property
    def shutdown_reason(self) -> str:
        if self._shutdown_msg is None:
            return ""
        raw = self._shutdown_msg.get("static_string_id", "")
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    @property
    def last_ack_seq(self) -> int | None:
        return self._ack_seqs[-1] if self._ack_seqs else None

    @property
    def next_tx_seq(self) -> int:
        return self._tx_seq

    def _ctrl_cmd(self, cmd: str, timeout_s: float = 5.0) -> str:
        if self._closed:
            raise RuntimeError(f"[{self.name}] SimulatorMCU is closed")
        os.write(self._ctrl_w_fd, (cmd + "\n").encode("ascii"))
        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        while b"\n" not in buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"[{self.name}] Control command timed out: {cmd!r}")
            r, _, _ = select.select([self._ctrl_r_fd], [], [], min(0.05, rem))
            if r:
                chunk = os.read(self._ctrl_r_fd, 4096)
                if not chunk:
                    raise EOFError(f"[{self.name}] Control pipe closed during {cmd!r}")
                buf.extend(chunk)
        line = bytes(buf).split(b"\n", 1)[0].decode("ascii", errors="replace").strip()
        return line

    @staticmethod
    def _parse_kv(resp: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for tok in resp.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    out[k] = int(v, 0)
                except ValueError:
                    pass
        return out

    # -- Sideband virtual clock & hardware injection -------------------------

    def stats(self) -> McuStats:
        resp = self._ctrl_cmd("STATS")
        kv = self._parse_kv(resp)
        return McuStats(
            clock=kv.get("clock", 0),
            is_shutdown=bool(kv.get("shutdown", 0)),
            timers_dispatched=kv.get("timers", 0),
            step_toggles=kv.get("steps", 0),
            spi_transfers=kv.get("spi", 0),
            tim6_enabled=bool(kv.get("tim6_en", 0)),
            tim6_period_us=kv.get("tim6_us", 0),
            tim6_irqs=kv.get("tim6_irqs", 0),
            tim6_overlaps=kv.get("tim6_overlaps", 0),
        )

    def step_ticks(self, ticks: int) -> StepResult:
        resp = self._ctrl_cmd(f"STEP {int(ticks)}")
        kv = self._parse_kv(resp)
        self._poll_serial_nowait()
        return StepResult(
            clock=kv.get("clock", 0),
            timers_dispatched=kv.get("timers", 0),
            tim6_irqs=kv.get("tim6", 0),
            shutdown_hit=bool(kv.get("shutdown", 0)),
        )

    def step_us(self, us: int) -> StepResult:
        resp = self._ctrl_cmd(f"STEP_US {int(us)}")
        kv = self._parse_kv(resp)
        self._poll_serial_nowait()
        return StepResult(
            clock=kv.get("clock", 0),
            timers_dispatched=kv.get("timers", 0),
            tim6_irqs=kv.get("tim6", 0),
            shutdown_hit=bool(kv.get("shutdown", 0)),
        )

    def advance_to(self, target_clock: int) -> StepResult:
        resp = self._ctrl_cmd(f"ADVANCE_TO {int(target_clock)}")
        kv = self._parse_kv(resp)
        self._poll_serial_nowait()
        return StepResult(
            clock=kv.get("clock", 0),
            timers_dispatched=kv.get("timers", 0),
            tim6_irqs=kv.get("tim6", 0),
            shutdown_hit=bool(kv.get("shutdown", 0)),
        )

    def set_clock(self, clock_ticks: int) -> int:
        resp = self._ctrl_cmd(f"SET_CLOCK {int(clock_ticks)}")
        return self._parse_kv(resp).get("clock", 0)

    def set_pin(self, pin: int, val: int) -> None:
        resp = self._ctrl_cmd(f"SET_PIN {int(pin)} {1 if val else 0}")
        if not resp.startswith("OK"):
            raise RuntimeError(f"[{self.name}] SET_PIN failed: {resp}")

    def get_pin(self, pin: int) -> dict[str, int]:
        resp = self._ctrl_cmd(f"GET_PIN {int(pin)}")
        return self._parse_kv(resp)

    def set_adc(self, pin: int, val: int) -> None:
        resp = self._ctrl_cmd(f"SET_ADC {int(pin)} {int(val)}")
        if not resp.startswith("OK"):
            raise RuntimeError(f"[{self.name}] SET_ADC failed: {resp}")

    def set_tmc_reg(self, cs_pin: int, reg: int, val: int) -> None:
        resp = self._ctrl_cmd(f"SET_TMC_REG {int(cs_pin)} {int(reg)} {int(val) & 0xFFFFFFFF}")
        if not resp.startswith("OK"):
            raise RuntimeError(f"[{self.name}] SET_TMC_REG failed: {resp}")

    def get_tmc_reg(self, cs_pin: int, reg: int) -> int:
        resp = self._ctrl_cmd(f"GET_TMC_REG {int(cs_pin)} {int(reg)}")
        return self._parse_kv(resp).get("val", 0)

    def set_spi_timing(self, duration_ticks: int, allow_tim6_overlap: bool) -> None:
        resp = self._ctrl_cmd(
            f"SET_SPI_TIMING {int(duration_ticks)} {1 if allow_tim6_overlap else 0}"
        )
        if not resp.startswith("OK"):
            raise RuntimeError(f"[{self.name}] SET_SPI_TIMING failed: {resp}")

    def trigger_tim6(self, count: int = 1) -> dict[str, int]:
        resp = self._ctrl_cmd(f"TIM6_TICK {int(count)}")
        self._poll_serial_nowait()
        return self._parse_kv(resp)

    def drain_events(self, timeout_s: float = 5.0) -> list[HardwareEvent]:
        if self._closed:
            return []
        os.write(self._ctrl_w_fd, b"DRAIN_EVENTS\n")
        buf = bytearray()
        deadline = time.monotonic() + timeout_s
        while b"END_EVENTS\n" not in buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"[{self.name}] DRAIN_EVENTS timed out")
            r, _, _ = select.select([self._ctrl_r_fd], [], [], min(0.05, rem))
            if r:
                chunk = os.read(self._ctrl_r_fd, 16384)
                if not chunk:
                    break
                buf.extend(chunk)
        events: list[HardwareEvent] = []
        for raw_line in bytes(buf).splitlines():
            if raw_line == b"END_EVENTS" or not raw_line:
                continue
            rec = json.loads(raw_line.decode("ascii"))
            events.append(
                HardwareEvent(
                    clock=int(rec["clock"]),
                    kind=str(rec["kind"]),
                    pin=int(rec["pin"]),
                    aux=int(rec["aux"]),
                    value=int(rec["value"]),
                    data_hex=str(rec.get("data", "")),
                )
            )
        return events

    def extract_step_events(
        self,
        events: list[HardwareEvent],
        step_pin: int,
        dir_pin: int | None = None,
    ) -> list[StepEdgeEvent]:
        """Extract exact ``stepper.c`` step edge timings & direction from hardware events."""
        direction = 1
        last_step_clock: int | None = None
        cumulative = 0
        out: list[StepEdgeEvent] = []
        for ev in events:
            if dir_pin is not None and ev.pin == dir_pin and ev.kind in ("gpio_out", "gpio_toggle"):
                direction = 1 if ev.value else -1
            elif ev.pin == step_pin and ev.kind == "gpio_toggle":
                interval = 0 if last_step_clock is None else (ev.clock - last_step_clock)
                last_step_clock = ev.clock
                cumulative += direction
                out.append(
                    StepEdgeEvent(
                        clock=ev.clock,
                        pin=ev.pin,
                        level=ev.value,
                        direction=direction,
                        interval_ticks=interval,
                        cumulative_steps=cumulative,
                    )
                )
        return out

    # -- Binary Kalico msgproto wire I/O -------------------------------------

    def encode_command_frame(self, cmd_text: str, seq: int | None = None) -> tuple[int, bytes]:
        """Encode a Klipper command string into a framed binary ``msgproto`` block."""
        payload = self.mp.create_command(cmd_text)
        use_seq = self._tx_seq if seq is None else ((seq & MSG_SEQ_MASK) | MSG_DEST)
        frame = encode_msgproto_frame(self._mp_mod, use_seq, payload)
        if seq is None:
            self._tx_seq = MSG_DEST | ((self._tx_seq + 1) & MSG_SEQ_MASK)
        return use_seq, frame

    def send_raw_bytes(self, data: bytes) -> None:
        if self._closed or self._proc.stdin is None:
            raise RuntimeError(f"[{self.name}] SimulatorMCU stdin unavailable")
        self._proc.stdin.write(data)
        self._proc.stdin.flush()

    def send_command(self, cmd_text: str) -> int:
        """Send a real framed ``msgproto`` command and return its sequence byte."""
        seq, frame = self.encode_command_frame(cmd_text)
        self.send_raw_bytes(frame)
        return seq

    def _poll_serial_nowait(self) -> None:
        if self._closed or self._proc.stdout is None:
            return
        try:
            chunk = self._proc.stdout.read()
        except BlockingIOError:
            chunk = None
        if chunk:
            self._rx_buf.extend(chunk)
            self._parse_rx_buffer()

    def _parse_rx_buffer(self) -> None:
        while self._rx_buf:
            pkt_len = self.mp.check_packet(self._rx_buf)
            if pkt_len == 0:
                break
            if pkt_len < 0:
                del self._rx_buf[:-pkt_len]
                continue
            pkt = bytes(self._rx_buf[:pkt_len])
            del self._rx_buf[:pkt_len]
            seq_byte = pkt[1]
            if len(pkt) == MSG_MIN:
                # Pure ACK / NAK packet
                self._ack_seqs.append(seq_byte)
                continue
            msg = self.mp.parse(pkt)
            if msg.get("#name") == "shutdown":
                self._shutdown_msg = msg
            self._pending_msgs.append(msg)

    def recv_messages(
        self,
        timeout_s: float = 0.25,
        expected_name: str | None = None,
        min_count: int = 1,
    ) -> list[dict[str, Any]]:
        """Read and decode incoming binary ``msgproto`` responses."""
        self._poll_serial_nowait()
        deadline = time.monotonic() + timeout_s
        assert self._proc.stdout is not None

        while True:
            if expected_name is not None:
                if any(
                    m.get("#name") in (expected_name, "shutdown", "is_shutdown")
                    for m in self._pending_msgs
                ):
                    break
            elif len(self._pending_msgs) >= min_count:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            r, _, _ = select.select([self._proc.stdout], [], [], min(0.02, rem))
            if r:
                self._poll_serial_nowait()

        msgs = list(self._pending_msgs)
        self._pending_msgs.clear()
        return msgs

    def query(
        self,
        cmd_text: str,
        response_name: str,
        timeout_s: float = 0.5,
    ) -> dict[str, Any]:
        """Send a command and wait for a specific ``msgproto`` response (or shutdown)."""
        self.send_command(cmd_text)
        # Ensure MCU event loop processes RX even in lockstep mode
        self._ctrl_cmd("PING")
        msgs = self.recv_messages(timeout_s=timeout_s, expected_name=response_name)
        for m in msgs:
            if m.get("#name") == response_name:
                return m
        for m in msgs:
            if m.get("#name") in ("shutdown", "is_shutdown"):
                return m
        raise TimeoutError(
            f"[{self.name}] Timed out waiting for {response_name!r} after {cmd_text!r} "
            f"(got {msgs!r})"
        )

    def fetch_wire_identify(self) -> dict[str, Any]:
        """Retrieve the live compressed data dictionary over the wire via ``identify``."""
        raw = bytearray()
        offset = 0
        while True:
            resp = self.query(
                f"identify offset={offset} count=40",
                "identify_response",
                timeout_s=0.5,
            )
            data = resp.get("data", b"")
            if not data:
                break
            raw.extend(data)
            offset += len(data)
            if len(data) < 40:
                break
        return json.loads(zlib.decompress(bytes(raw)).decode("utf-8"))

    def get_clock(self) -> int:
        resp = self.query("get_clock", "clock")
        return int(resp["clock"])

    def configure_and_finalize(
        self,
        config_commands: list[str],
        *,
        oid_count: int = 16,
        crc: int = 0x13572468,
    ) -> None:
        """Send ``allocate_oids``, device ``config_*`` commands, and ``finalize_config``."""
        self.send_command(f"allocate_oids count={int(oid_count)}")
        for cmd in config_commands:
            self.send_command(cmd)
        self.send_command(f"finalize_config crc={int(crc)}")
        cfg = self.query("get_config", "config")
        if not cfg.get("is_config"):
            raise RuntimeError(f"[{self.name}] finalize_config failed: {cfg!r}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            os.write(self._ctrl_w_fd, b"QUIT\n")
        except OSError:
            pass
        for fd in (self._ctrl_w_fd, self._ctrl_r_fd):
            try:
                os.close(fd)
            except OSError:
                pass
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        if self._proc.stdout:
            try:
                self._proc.stdout.close()
            except OSError:
                pass
        if self._proc.stderr:
            try:
                self._proc.stderr.close()
            except OSError:
                pass
        try:
            self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# Scenario 1: Real stepper.c + endstop.c + trsync.c FIL
# ---------------------------------------------------------------------------


def run_stepper_trsync_fil(
    artifact: SimulatorBuildArtifact | None = None,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    step_count: int = 20,
    step_interval_us: int = 200,
    trigger_after_steps: int = 8,
) -> StepperTrsyncFilResult:
    """Verify real ``stepper.c`` step timings and mid-move ``endstop``/``trsync`` halt."""
    art = artifact or build_simulator_mcu(kalico_repo=kalico_repo)
    ticks_per_us = art.clock_freq_hz // 1_000_000
    interval_ticks = step_interval_us * ticks_per_us

    step_pin = 0  # PA0
    dir_pin = 1   # PA1
    endstop_pin = 2  # PA2

    with SimulatorMCU(art, clock_mode="lockstep", name="mcu_stepper") as mcu:
        mcu.configure_and_finalize(
            [
                "config_stepper oid=0 step_pin=PA0 dir_pin=PA1 "
                "invert_step=-1 step_pulse_ticks=0",
                "config_trsync oid=1",
                "config_endstop oid=2 pin=PA2 pull_up=1",
            ],
            oid_count=8,
        )
        mcu.drain_events()

        start_clock = mcu.get_clock()
        first_step_clock = start_clock + 500 * ticks_per_us

        # Arm trsync + endstop homing + stepper stop_on_trigger
        mcu.send_command(
            f"trsync_start oid=1 report_clock={start_clock + 1000 * ticks_per_us} "
            f"report_ticks={2000 * ticks_per_us} expire_reason={TRSYNC_REASON_PAST_END_TIME}"
        )
        mcu.send_command(
            f"trsync_set_timeout oid=1 clock={start_clock + 50_000 * ticks_per_us}"
        )
        mcu.send_command("stepper_stop_on_trigger oid=0 trsync_oid=1")
        mcu.send_command(
            f"endstop_home oid=2 clock={start_clock + 200 * ticks_per_us} "
            f"sample_ticks={10 * ticks_per_us} sample_count=2 "
            f"rest_ticks={50 * ticks_per_us} pin_value=1 "
            f"trsync_oid=1 trigger_reason={TRSYNC_REASON_ENDSTOP_HIT}"
        )

        # Queue real stepper.c move: constant-velocity train of `step_count` steps
        mcu.send_command("set_next_step_dir oid=0 dir=1")
        mcu.send_command(f"reset_step_clock oid=0 clock={start_clock}")
        mcu.send_command(
            f"queue_step oid=0 interval={first_step_clock - start_clock} count=1 add=0"
        )
        if step_count > 1:
            mcu.send_command(
                f"queue_step oid=0 interval={interval_ticks} count={step_count - 1} add=0"
            )

        # Step up to right after `trigger_after_steps` steps, then assert endstop pin!
        trigger_clock = (
            first_step_clock
            + (trigger_after_steps - 1) * interval_ticks
            + (interval_ticks // 4)
        )
        mcu.advance_to(trigger_clock)
        mcu.set_pin(endstop_pin, 1)

        # Step past the remaining scheduled move horizon to verify zero post-trigger steps
        end_clock = first_step_clock + (step_count + 4) * interval_ticks
        mcu.advance_to(end_clock)

        msgs = mcu.recv_messages(timeout_s=0.1, min_count=0)
        trsync_msgs = [
            m
            for m in msgs
            if m.get("#name") == "trsync_state" and not m.get("can_trigger")
        ]
        if not trsync_msgs:
            # Query trsync_trigger/state fallback if not yet drained
            mcu._ctrl_cmd("PING")
            msgs.extend(mcu.recv_messages(timeout_s=0.1, min_count=0))
            trsync_msgs = [
                m
                for m in msgs
                if m.get("#name") == "trsync_state" and not m.get("can_trigger")
            ]

        pos_resp = mcu.query("stepper_get_position oid=0", "stepper_position")
        reported_pos = int(pos_resp["pos"])
        events = mcu.drain_events()
        edges = mcu.extract_step_events(events, step_pin=step_pin, dir_pin=dir_pin)

    # First step happens at first_step_clock; endstop oversamples (2 samples @ 10 us + <=50 us rest)
    # so trigger fires within ~70 us (< 1 step interval of 200 us).
    trigger_window_end = trigger_clock + 120 * ticks_per_us
    before_edges = [e for e in edges if e.clock <= trigger_window_end]
    after_edges = [e for e in edges if e.clock > trigger_window_end]

    intervals = [e.interval_ticks for e in before_edges[1:]]
    mean_interval = sum(intervals) / len(intervals) if intervals else 0.0
    max_err = max((abs(iv - interval_ticks) for iv in intervals), default=0)

    trsync_triggered = bool(trsync_msgs)
    trsync_reason = int(trsync_msgs[0]["trigger_reason"]) if trsync_msgs else 0

    passed = (
        trsync_triggered
        and trsync_reason == TRSYNC_REASON_ENDSTOP_HIT
        and len(before_edges) == trigger_after_steps
        and len(after_edges) == 0
        and reported_pos == len(edges)
        and max_err <= 2
    )

    return StepperTrsyncFilResult(
        clock_freq_hz=art.clock_freq_hz,
        step_edges=tuple(edges),
        expected_steps_before_trigger=trigger_after_steps,
        observed_steps_before_trigger=len(before_edges),
        observed_steps_after_trigger=len(after_edges),
        stepper_reported_position=reported_pos,
        trsync_triggered=trsync_triggered,
        trsync_reason=trsync_reason,
        mean_interval_ticks=mean_interval,
        max_interval_error_ticks=max_err,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Scenario 2: Multi-MCU Clock Skew & Host Scheduling Stall Faults
# ---------------------------------------------------------------------------


def run_multi_mcu_clock_skew_fault(
    artifact: SimulatorBuildArtifact | None = None,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    skew_ppm: float = 250.0,
    initial_offset_us: int = 40_000,
    host_stall_ms: float = 35.0,
    trsync_timeout_ms: float = 25.0,
) -> MultiMcuSkewFaultResult:
    """Reproduce multi-MCU clock skew, ``Timer too close``, and ``TRSYNC_TIMEOUT``."""
    art = artifact or build_simulator_mcu(kalico_repo=kalico_repo)
    ticks_per_us = art.clock_freq_hz // 1_000_000
    initial_offset_ticks = int(initial_offset_us) * ticks_per_us

    # Launch two real simulator MCUs: mainboard (t=0) and CAN toolhead (skewed + offset)
    with (
        SimulatorMCU(art, clock_mode="lockstep", initial_clock=0, name="mcu_main") as mcu_main,
        SimulatorMCU(
            art,
            clock_mode="lockstep",
            initial_clock=initial_offset_ticks,
            name="mcu_toolhead",
        ) as mcu_th,
    ):
        mcu_main.configure_and_finalize(
            [
                "config_stepper oid=0 step_pin=PA0 dir_pin=PA1 invert_step=-1 step_pulse_ticks=0",
                "config_trsync oid=1",
            ],
            oid_count=8,
        )
        mcu_th.configure_and_finalize(
            [
                "config_stepper oid=0 step_pin=PA0 dir_pin=PA1 invert_step=-1 step_pulse_ticks=0",
                "config_trsync oid=1",
            ],
            oid_count=8,
        )

        # Advance both MCUs for 100 ms of simulated time with realistic crystal skew_ppm
        sim_window_us = 100_000
        main_ticks = sim_window_us * ticks_per_us
        th_ticks = int(round(main_ticks * (1.0 + skew_ppm * 1e-6)))
        mcu_main.step_ticks(main_ticks)
        mcu_th.step_ticks(th_ticks)

        c_main = mcu_main.get_clock()
        c_th = mcu_th.get_clock()
        measured_delta = c_th - c_main

        # --- Sub-test A: Reproduce real TRSYNC_TIMEOUT on toolhead under host stall ---
        # Start multi-MCU trsync on toolhead with 25 ms timeout; stall host for 35 ms
        timeout_ticks = int(round(trsync_timeout_ms * 1000.0 * ticks_per_us))
        stall_ticks = int(round(host_stall_ms * 1000.0 * ticks_per_us))
        mcu_th.send_command(
            f"trsync_start oid=1 report_clock={c_th + 5_000 * ticks_per_us} "
            f"report_ticks={5_000 * ticks_per_us} expire_reason={TRSYNC_REASON_PAST_END_TIME}"
        )
        mcu_th.send_command(f"trsync_set_timeout oid=1 clock={c_th + timeout_ticks}")
        mcu_th.step_ticks(stall_ticks)
        th_msgs = mcu_th.recv_messages(timeout_s=0.2, expected_name="trsync_state")
        timeout_msgs = [
            m
            for m in th_msgs
            if m.get("#name") == "trsync_state" and not m.get("can_trigger")
        ]
        trsync_timeout_triggered = bool(timeout_msgs)
        trsync_timeout_reason = (
            int(timeout_msgs[-1]["trigger_reason"]) if timeout_msgs else 0
        )

        # --- Sub-test B: Reproduce real sched.c "Timer too close" under host stall ---
        # Host planned a step at c_main + 10 ms, but stalled for 35 ms before delivering it
        planned_step_clock = c_main + 10_000 * ticks_per_us
        mcu_main.step_ticks(stall_ticks)
        mcu_main.send_command("set_next_step_dir oid=0 dir=1")
        mcu_main.send_command(f"reset_step_clock oid=0 clock={planned_step_clock}")
        mcu_main.send_command(f"queue_step oid=0 interval={100 * ticks_per_us} count=4 add=0")
        mcu_main._ctrl_cmd("PING")
        main_msgs = mcu_main.recv_messages(timeout_s=0.3, expected_name="shutdown")
        shutdown_msgs = [m for m in main_msgs if m.get("#name") == "shutdown"]
        ttc_triggered = bool(shutdown_msgs) or mcu_main.is_shutdown
        ttc_reason = mcu_main.shutdown_reason

    expected_skew_delta = initial_offset_ticks + (th_ticks - main_ticks)
    passed = (
        abs(measured_delta - expected_skew_delta) <= 50
        and ttc_triggered
        and "Timer too close" in ttc_reason
        and trsync_timeout_triggered
        and trsync_timeout_reason == TRSYNC_REASON_PAST_END_TIME
    )

    return MultiMcuSkewFaultResult(
        main_clock_hz=art.clock_freq_hz,
        toolhead_clock_hz=art.clock_freq_hz,
        injected_skew_ppm=skew_ppm,
        initial_offset_ticks=initial_offset_ticks,
        measured_clock_delta_ticks=measured_delta,
        timer_too_close_triggered=ttc_triggered,
        timer_too_close_reason=ttc_reason,
        trsync_timeout_triggered=trsync_timeout_triggered,
        trsync_timeout_reason=trsync_timeout_reason,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Scenario 3: CAN-FD Toolhead Transport Fault Injection (EBB36 / SB2209)
# ---------------------------------------------------------------------------


class CanFdTransportBridge:
    """Models a CAN-FD / CAN toolhead transport (EBB36/SB2209) with fault injection.

    Sits between the host controller and a real ``SimulatorMCU``, injecting:
    - CAN-FD frame serialization & arbitration burst delays (advancing virtual clock).
    - Deterministic frame drops & 1-bit CRC corruption (verifying real
      ``command.c`` NAK/re-sync and sequence-number retransmission recovery).
    - Sustained bus blackouts that trip real ``trsync.c`` ``TRSYNC_TIMEOUT``.
    """

    def __init__(self, mcu: SimulatorMCU, profile: CanFdFaultProfile) -> None:
        self.mcu = mcu
        self.profile = profile
        self.frames_attempted: int = 0
        self.frames_dropped: int = 0
        self.frames_corrupted: int = 0
        self.retransmits_recovered: int = 0
        self.max_arbitration_delay_us: int = 0

    def send_reliable(self, cmd_text: str, response_name: str) -> dict[str, Any]:
        """Transmit ``cmd_text`` over faulted CAN-FD with Klipper-style retransmission."""
        seq, frame = self.mcu.encode_command_frame(cmd_text)
        drop_set = set(self.profile.drop_frame_indices)
        corrupt_set = set(self.profile.corrupt_crc_indices)

        for attempt in range(8):
            idx = self.frames_attempted
            self.frames_attempted += 1

            # Arbitration burst latency on faulted/contended CAN frames
            delay_us = self.profile.base_latency_us
            if attempt > 0 or idx in drop_set or idx in corrupt_set:
                delay_us += self.profile.arbitration_burst_us
            if delay_us > self.max_arbitration_delay_us:
                self.max_arbitration_delay_us = delay_us
            self.mcu.step_us(delay_us)

            if idx in drop_set:
                # Frame dropped in flight on CAN-FD bus (MCU never sees it)
                self.frames_dropped += 1
                continue

            if idx in corrupt_set:
                # Flip 1 bit in CRC trailer; real command.c rejects & sends NAK
                self.frames_corrupted += 1
                corrupted = bytearray(frame)
                corrupted[-2] ^= 0x01
                self.mcu.send_raw_bytes(bytes(corrupted))
                self.mcu._ctrl_cmd("PING")
                # Drain NAK so sequence re-sync is observed
                self.mcu.recv_messages(timeout_s=0.05, min_count=0)
                continue

            # Deliver intact frame with the original sequence byte
            self.mcu.send_raw_bytes(frame)
            self.mcu._ctrl_cmd("PING")
            msgs = self.mcu.recv_messages(timeout_s=0.25, expected_name=response_name)
            for m in msgs:
                if m.get("#name") == response_name:
                    if attempt > 0:
                        self.retransmits_recovered += 1
                    return m
            for m in msgs:
                if m.get("#name") in ("shutdown", "is_shutdown"):
                    return m

        raise TimeoutError(
            f"CAN-FD reliable transmit failed for {cmd_text!r} (seq={seq:#x})"
        )


def run_canfd_transport_fault(
    artifact: SimulatorBuildArtifact | None = None,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    profile: CanFdFaultProfile | None = None,
) -> CanFdFaultResult:
    """Exercise real Kalico toolhead MCU firmware under CAN-FD drops, bursts & ADC faults."""
    art = artifact or build_simulator_mcu(kalico_repo=kalico_repo)
    prof = profile or CanFdFaultProfile()
    ticks_per_us = art.clock_freq_hz // 1_000_000

    adc_pin = 192  # analog0 (hotend thermistor)
    pwm_pin = 208  # pwm0 (hotend heater)

    with SimulatorMCU(art, clock_mode="lockstep", name="mcu_ebb36") as mcu:
        mcu.configure_and_finalize(
            [
                "config_stepper oid=0 step_pin=PA0 dir_pin=PA1 invert_step=-1 step_pulse_ticks=0",
                "config_trsync oid=1",
                "config_analog_in oid=2 pin=analog0",
                f"config_pwm_out oid=3 pin=pwm0 cycle_ticks={1000 * ticks_per_us} "
                f"value=0 default_value=0 max_duration={5_000_000 * ticks_per_us}",
            ],
            oid_count=8,
        )

        bridge = CanFdTransportBridge(mcu, prof)

        # 1. Send 4 queries across drop + CRC-corruption + arbitration-burst faults
        clocks: list[int] = []
        for _ in range(4):
            resp = bridge.send_reliable("get_clock", "clock")
            clocks.append(int(resp["clock"]))
        recovered_cleanly = (
            len(clocks) == 4
            and all(clocks[i] < clocks[i + 1] for i in range(len(clocks) - 1))
            and not mcu.is_shutdown
            and bridge.frames_dropped >= len(prof.drop_frame_indices)
            and bridge.frames_corrupted >= len(prof.corrupt_crc_indices)
            and bridge.retransmits_recovered >= 1
        )

        # 2. Sustained CAN-FD bus blackout (> trsync_timeout_ms) trips real trsync.c timeout
        now = mcu.get_clock()
        timeout_ticks = int(round(prof.trsync_timeout_ms * 1000.0 * ticks_per_us))
        blackout_ticks = int(round(prof.blackout_duration_ms * 1000.0 * ticks_per_us))
        mcu.send_command(
            f"trsync_start oid=1 report_clock={now + 5_000 * ticks_per_us} "
            f"report_ticks={5_000 * ticks_per_us} expire_reason={TRSYNC_REASON_COMMS_TIMEOUT}"
        )
        mcu.send_command(f"trsync_set_timeout oid=1 clock={now + timeout_ticks}")
        mcu.step_ticks(blackout_ticks)
        msgs = mcu.recv_messages(timeout_s=0.2, expected_name="trsync_state")
        trsync_hits = [
            m
            for m in msgs
            if m.get("#name") == "trsync_state" and not m.get("can_trigger")
        ]
        blackout_triggered = bool(trsync_hits)
        blackout_reason = (
            int(trsync_hits[-1]["trigger_reason"]) if trsync_hits else 0
        )

        # 3. Thermistor open-circuit ADC fault (value=4095 > max_value=3800) trips adccmds.c
        now2 = mcu.get_clock()
        mcu.set_adc(adc_pin, 4095)
        mcu.send_command(
            f"query_analog_in oid=2 clock={now2 + 1000 * ticks_per_us} "
            f"sample_ticks={100 * ticks_per_us} sample_count=1 "
            f"rest_ticks={2000 * ticks_per_us} min_value=100 max_value=3800 "
            f"range_check_count=2"
        )
        mcu.step_us(10_000)
        mcu.recv_messages(timeout_s=0.2, expected_name="shutdown")
        adc_shutdown = mcu.is_shutdown
        adc_reason = mcu.shutdown_reason

    passed = (
        recovered_cleanly
        and blackout_triggered
        and blackout_reason == TRSYNC_REASON_COMMS_TIMEOUT
        and adc_shutdown
        and "ADC out of range" in adc_reason
    )

    return CanFdFaultResult(
        board_model=prof.board_model,
        frames_attempted=bridge.frames_attempted,
        frames_dropped=bridge.frames_dropped,
        frames_corrupted=bridge.frames_corrupted,
        retransmits_recovered=bridge.retransmits_recovered,
        max_arbitration_delay_us=bridge.max_arbitration_delay_us,
        recovered_cleanly_after_drops=recovered_cleanly,
        blackout_triggered_trsync_timeout=blackout_triggered,
        blackout_trsync_reason=blackout_reason,
        adc_fault_triggered_shutdown=adc_shutdown,
        adc_fault_reason=adc_reason,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Scenario 4: Real tmc4671_sync.c TIM6 ISR & SPI-Overlap Verification
# ---------------------------------------------------------------------------


def run_tmc4671_tim6_overlap_fil(
    artifact: SimulatorBuildArtifact | None = None,
    *,
    kalico_repo: str | pathlib.Path | None = None,
    sync_rate_hz: int = 2000,
) -> Tim6OverlapFilResult:
    """Run real ``src/tmc4671_sync.c`` ``TIM6_DAC_IRQHandler`` inside the simulator MCU."""
    art = artifact or build_simulator_mcu(kalico_repo=kalico_repo, enable_tim6_emu=True)
    if not art.enable_tim6_emu:
        raise ValueError("TIM6 overlap FIL requires build_simulator_mcu(enable_tim6_emu=True)")

    ticks_per_us = art.clock_freq_hz // 1_000_000
    period_us = max(50, int(round(1_000_000 / sync_rate_hz)))
    rest_ticks = period_us * ticks_per_us

    leader_cs = 4    # PA4
    follower_cs = 5  # PA5
    pos_offset = 500
    leader_target = 10_000

    with SimulatorMCU(art, clock_mode="lockstep", name="mcu_ouroboros") as mcu:
        # Configure SPI2 Leader + Follower + tmc4671_sync (mode 1 = position_equalizer)
        mcu.configure_and_finalize(
            [
                "config_spi oid=0 pin=PA4 cs_active_high=0",
                "spi_set_bus oid=0 spi_bus=spi2 mode=3 rate=8000000",
                "config_spi oid=1 pin=PA5 cs_active_high=0",
                "spi_set_bus oid=1 spi_bus=spi2 mode=3 rate=8000000",
                "config_tmc4671_sync oid=2 leader_spi_oid=0 follower_spi_oid=1 "
                "traj_decim=1 sync_mode=1 eq_gain_q16=0 eq_deadband=0 max_trim=4000 "
                "slosh_gain_q8=0",
            ],
            oid_count=8,
        )

        # Populate virtual TMC4671 registers on Leader & Follower
        for cs in (leader_cs, follower_cs):
            mcu.set_tmc_reg(cs, TMC4671_REG_MODE_RAMP_MODE_MOTION, 3)
            mcu.set_tmc_reg(cs, TMC4671_REG_PID_TORQUE_FLUX_TARGET, 0)
        mcu.set_tmc_reg(leader_cs, TMC4671_REG_PID_POSITION_TARGET, leader_target)
        mcu.set_tmc_reg(leader_cs, TMC4671_REG_PID_POSITION_ACTUAL, leader_target)
        mcu.set_tmc_reg(follower_cs, TMC4671_REG_PID_POSITION_TARGET, leader_target + pos_offset)
        mcu.set_tmc_reg(follower_cs, TMC4671_REG_PID_POSITION_ACTUAL, leader_target + pos_offset)

        # Start TIM6 AWD hardware engine
        mcu.send_command(
            f"tmc4671_sync_start oid=2 clock=0 rest_ticks={rest_ticks} pos_offset={pos_offset}"
        )
        mcu._ctrl_cmd("PING")

        # 1) Clean operation: advance 5 TIM6 periods with zero SPI overlap
        #    (2 ticks to pass mode-second safety gate, then mirror updated leader_target)
        mcu.step_us(period_us * 3)
        new_leader_target = leader_target + 1234
        mcu.set_tmc_reg(leader_cs, TMC4671_REG_PID_POSITION_TARGET, new_leader_target)
        mcu.set_tmc_reg(leader_cs, TMC4671_REG_PID_POSITION_ACTUAL, new_leader_target)
        mcu.set_tmc_reg(
            follower_cs,
            TMC4671_REG_PID_POSITION_ACTUAL,
            new_leader_target + pos_offset,
        )
        mcu.step_us(period_us * 3)

        st_clean = mcu.query("tmc4671_sync_status oid=2", "tmc4671_sync_status_response")
        clean_cycles = int(st_clean["cycle_count"])
        clean_overruns = int(st_clean["overrun_count"])
        follower_mirrored = mcu.get_tmc_reg(follower_cs, TMC4671_REG_PID_POSITION_TARGET)
        expected_mirrored = new_leader_target + pos_offset

        # 2) Inject TIM6 ISR overlap during active host spi_transfer (kalico_spi_active > 0)
        #    Duration > 1 TIM6 period guarantees TIM6 fires mid-SPI-transfer!
        mcu.set_spi_timing(duration_ticks=rest_ticks + 100 * ticks_per_us, allow_tim6_overlap=True)
        for _ in range(3):
            mcu.query("spi_transfer oid=0 data=6800000000", "spi_transfer_response")
        st_overlap = mcu.query("tmc4671_sync_status oid=2", "tmc4671_sync_status_response")
        overlap_overruns = int(st_overlap["overrun_count"])
        sim_stats_after_overlap = mcu.stats()

        # 3) Pause/resume serialization: host pauses TIM6 before pipelined SPI access
        mcu.send_command("tmc4671_sync_pause oid=2")
        mcu._ctrl_cmd("PING")
        mcu.query("spi_transfer oid=0 data=0100000000", "spi_transfer_response")
        mcu.step_us(period_us * 3)
        st_paused = mcu.query("tmc4671_sync_status oid=2", "tmc4671_sync_status_response")
        paused_count = int(st_paused["paused_count"])
        overruns_during_pause = int(st_paused["overrun_count"]) - overlap_overruns
        mcu.set_spi_timing(duration_ticks=0, allow_tim6_overlap=False)
        mcu.send_command("tmc4671_sync_resume oid=2")
        mcu._ctrl_cmd("PING")

        # 4) Following-error E-stop: inject |0x68 - 0x6B| = 20,000 > 16,384 counts
        mcu.set_tmc_reg(leader_cs, TMC4671_REG_PID_POSITION_ACTUAL, new_leader_target - 20_000)
        mcu.step_us(period_us * 3)
        mcu.recv_messages(timeout_s=0.2, expected_name="shutdown")
        estop_triggered = mcu.is_shutdown
        estop_reason = mcu.shutdown_reason
        stats_after_estop = mcu.stats()
        tim6_stopped = not stats_after_estop.tim6_enabled

    passed = (
        clean_cycles >= 4
        and clean_overruns == 0
        and follower_mirrored == expected_mirrored
        and overlap_overruns >= 3
        and sim_stats_after_overlap.tim6_overlaps >= 3
        and paused_count >= 2
        and overruns_during_pause == 0
        and estop_triggered
        and "AWD Following Error E-Stop Triggered" in estop_reason
        and tim6_stopped
    )

    return Tim6OverlapFilResult(
        sync_rate_hz=sync_rate_hz,
        clean_cycle_count=clean_cycles,
        clean_overrun_count=clean_overruns,
        follower_mirrored_target=follower_mirrored,
        expected_mirrored_target=expected_mirrored,
        overlap_overrun_count=overlap_overruns,
        overlap_tim6_telemetry_count=sim_stats_after_overlap.tim6_overlaps,
        paused_count=paused_count,
        pause_prevented_new_overruns=(overruns_during_pause == 0),
        estop_triggered=estop_triggered,
        estop_reason=estop_reason,
        tim6_stopped_after_estop=tim6_stopped,
        passed=passed,
    )


# ---------------------------------------------------------------------------
# Optional Renode / ARM STM32H723 Verification Config Hook
# ---------------------------------------------------------------------------


def probe_renode_and_arm_toolchain() -> RenodeToolchainStatus:
    """Detect optional Renode and ``arm-none-eabi-gcc`` binaries on the host."""
    renode = shutil.which("renode")
    arm_gcc = shutil.which("arm-none-eabi-gcc")
    arm_objcopy = shutil.which("arm-none-eabi-objcopy")
    missing: list[str] = []
    if not renode:
        missing.append("renode")
    if not arm_gcc:
        missing.append("arm-none-eabi-gcc")
    return RenodeToolchainStatus(
        renode_path=renode,
        arm_gcc_path=arm_gcc,
        arm_objcopy_path=arm_objcopy,
        available=bool(renode and arm_gcc),
        skipped_reason=(
            None if (renode and arm_gcc) else f"Optional toolchain not installed: {', '.join(missing)}"
        ),
    )


def generate_renode_stm32h723_config(
    output_dir: str | pathlib.Path,
    *,
    elf_path: str | pathlib.Path | None = None,
    clock_hz: int = STM32H723_CLOCK_HZ,
    tim6_rate_hz: int = 2000,
) -> RenodeConfigBundle:
    """Generate Renode STM32H723ZG ``.repl`` & ``.resc`` verification configs for Ouroboros."""
    out = pathlib.Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    repl_path = out / "ouroboros_stm32h723.repl"
    resc_path = out / "verify_ouroboros_stm32h723.resc"
    elf_str = str(elf_path) if elf_path is not None else "$ORIGIN/klipper_stm32h723.elf"

    repl_text = f"""\
// Renode STM32H723ZG (Isik's Tech Ouroboros) verification platform
// Generated by printsim.sil.mcu_c_fil.generate_renode_stm32h723_config
using "platforms/cpus/stm32h743.repl"

// 480 MHz Cortex-M7 core clock (STM32H723ZG)
nvic:
    systickFrequency: {int(clock_hz)}

// TIM6 dedicated AWD TMC4671 sync timer (1 MHz prescaled tick -> {int(tim6_rate_hz)} Hz IRQ)
tim6: Timers.STM32_Timer @ sysbus 0x40001000
    -> nvic@54
    frequency: 1000000
    initialLimit: {max(10, int(round(1_000_000 / tim6_rate_hz)) - 1)}

// Isolated SPI2 bus for Leader + Follower TMC4671 FOC ASICs
spi2: SPI.STM32SPI @ sysbus 0x40003800
    -> nvic@36
"""

    resc_text = f"""\
# Renode STM32H723ZG Ouroboros FIL verification script
mach create "ouroboros_stm32h723"
machine LoadPlatformDescription @{repl_path}
emulation CreateServerSocketTerminal 3456 "kalico_uart" false
connector Connect sysbus.usart1 kalico_uart
sysbus LoadELF @{elf_str}
machine StartGdbServer 3333
# Advance deterministically in virtual time:
# emulate RunFor "0.05"
"""

    repl_path.write_text(repl_text, encoding="utf-8")
    resc_path.write_text(resc_text, encoding="utf-8")

    return RenodeConfigBundle(
        repl_path=repl_path,
        resc_path=resc_path,
        clock_hz=clock_hz,
        tim6_rate_hz=tim6_rate_hz,
        toolchain=probe_renode_and_arm_toolchain(),
    )

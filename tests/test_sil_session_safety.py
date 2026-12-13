"""Safety boundaries shared by Studio, MCP and command-line virtual printers."""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from printsim.api.server import create_app
from printsim.cli import app
from printsim.sil import klippy_batch, virtual_mcu

MAIN = "[mcu]\nserial: {serial}\n"
MULTI = MAIN + "[mcu tool]\nserial: {serial_tool}\n"


@pytest.mark.parametrize("cfg", [
    "[mcu]\nserial: /dev/physical",
    MAIN + "[mcu tool]\nserial: /dev/physical",
    MAIN + "[mcu tool]\nserial={serial}",
    MAIN + "[mcu tool]\nserial: {serial_other}",
    MAIN + "canbus_uuid: abc",
    MAIN + "[include machine.cfg]",
    MAIN + "option: !!include machine.cfg",
    MAIN + "#*# [mcu tool]\n#*# serial = /dev/physical",
    MAIN + "serial = /dev/physical",
    MAIN + "[mcu tool]\nserial: {serial_tool}suffix",
])
def test_bad_transports_rejected_before_start(tmp_path, monkeypatch, cfg):
    monkeypatch.setattr(virtual_mcu, "is_klippy_batch_available", lambda _: True)
    monkeypatch.setattr(virtual_mcu, "_ensure_kalico_c_helper_compiled", lambda _: pytest.fail("started"))
    with pytest.raises(ValueError):
        virtual_mcu.LiveKlippySession(tmp_path, cfg).start()


@pytest.mark.parametrize("phase", ["second_pty", "python", "process"])
def test_failed_start_releases_every_board(tmp_path, monkeypatch, phase):
    stopped = []
    def fail(*args, **kwargs):
        raise OSError("startup failed")

    def start(board):
        if phase == "second_pty" and board.name == "tool":
            fail()
        return f"/virtual/{board.name}"

    monkeypatch.setattr(virtual_mcu, "is_klippy_batch_available", lambda _: True)
    monkeypatch.setattr(virtual_mcu, "_ensure_kalico_c_helper_compiled", lambda _: None)
    monkeypatch.setattr(virtual_mcu.VirtualMCU, "start_pty", start)
    monkeypatch.setattr(virtual_mcu.VirtualMCU, "stop", lambda board: stopped.append(board.name))
    monkeypatch.setattr(virtual_mcu, "_resolve_kalico_python", fail if phase == "python" else lambda _: "python")
    monkeypatch.setattr(virtual_mcu.subprocess, "Popen", fail)
    session = virtual_mcu.LiveKlippySession(tmp_path, MULTI, auto_bind_cfg=False)
    with pytest.raises(OSError, match="startup failed"):
        with session:
            pytest.fail("entered failed session")
    assert stopped == ["mcu", "tool"]
    assert session._tmpdir is None and not session.mcus
    assert not session.cfg_path.parent.exists()


def test_studio_only_uses_server_checkout_and_trusted_origins(tmp_path, monkeypatch):
    monkeypatch.setenv("KALICO_REPO", str(tmp_path / "trusted"))
    client = TestClient(create_app())
    for route in ["run", "virtual-printer", "compare-firmwares", "virtual-print"]:
        path = "/api/sil/" + route
        payload = {"kalico_repo": str(tmp_path / "other")}
        assert client.post(path, json=payload).status_code == 400
        for origin in ("null", "http://localhost.example.org", "https://example.org"):
            assert client.post(path, json={}, headers={"Origin": origin}).status_code == 403
            assert client.options(path, headers={"Origin": origin}).status_code == 403
        for origin in ("http://127.0.0.1:8000", "https://jumpybeetroot.github.io"):
            assert client.post(path, json=payload, headers={"Origin": origin}).status_code == 400


@pytest.mark.parametrize("kind", ["file", "dangling", "replacement", "normal"])
def test_virtual_printer_only_removes_own_link(tmp_path, monkeypatch, kind):
    link = tmp_path / "public"
    other = tmp_path / "other"
    if kind == "file":
        link.write_text("keep")
    elif kind == "dangling":
        link.symlink_to(other)

    def run(*args, **kwargs):
        if kind == "replacement":
            link.unlink()
            link.symlink_to(other)
        return []

    session = SimpleNamespace(uds_path=tmp_path / "session",
                              api=SimpleNamespace(run_gcode=run, query_objects=lambda _: {}))
    monkeypatch.setattr(klippy_batch, "is_klippy_batch_available", lambda _: True)
    monkeypatch.setattr(virtual_mcu, "LiveKlippySession", lambda *a, **kw: nullcontext(session))
    result = CliRunner().invoke(app, ["virtual-printer", "--uds", str(link)])
    assert result.exit_code == (2 if kind in ("file", "dangling") else 0), result.output
    if kind == "file":
        assert link.read_text() == "keep"
    elif kind == "normal":
        assert not link.is_symlink()
    else:
        assert link.readlink() == other

def test_pty_configuration_failure_closes_both_descriptors(monkeypatch):
    board = virtual_mcu.VirtualMCU()
    fds = os.pipe()
    monkeypatch.setattr(virtual_mcu.pty, "openpty", lambda: fds)
    with pytest.raises(virtual_mcu.termios.error):
        board.start_pty()
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_compiled_board_launch_failure_closes_both_pipes(monkeypatch, tmp_path):
    fds = []
    pipe = os.pipe

    def tracked_pipe():
        pair = pipe()
        fds.extend(pair)
        return pair

    def fail(*args, **kwargs):
        raise OSError("launch failed")

    monkeypatch.setattr(virtual_mcu.os, "pipe", tracked_pipe)
    monkeypatch.setattr(virtual_mcu.subprocess, "Popen", fail)
    with pytest.raises(OSError, match="launch failed"):
        virtual_mcu.LiveCcoreMcuHandle(tmp_path / "board", tmp_path / "link")
    assert len(fds) == 4
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)

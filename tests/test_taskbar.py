"""Tests for the Windows taskbar integration (AUMID + Start Menu shortcut)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from local_language_reactor import taskbar
from local_language_reactor.config import APP_ID, PROJECT_ROOT


class FakeResult:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _fake_runner(calls: list[list[str]], *, returncode: int = 0, stdout: str | None = None):
    def run(cmd, **kwargs):
        calls.append(list(cmd))
        lnk = Path(cmd[cmd.index("-Lnk") + 1])
        lnk.parent.mkdir(parents=True, exist_ok=True)
        lnk.write_bytes(b"fake-lnk")
        return FakeResult(returncode, f"OK:{APP_ID}\n" if stdout is None else stdout)

    return run


@pytest.fixture()
def fake_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    python = tmp_path / "python.exe"
    pythonw = tmp_path / "pythonw.exe"
    python.write_bytes(b"")
    pythonw.write_bytes(b"")
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(sys, "executable", str(python))
    return python


def test_shortcut_builder_script_is_ascii_only() -> None:
    # Windows PowerShell 5.1 reads BOM-less scripts with the ANSI code page; any
    # non-ASCII byte would corrupt paths/arguments baked into the script.
    data = taskbar.SHORTCUT_SCRIPT.read_bytes()
    assert data
    assert max(data) < 128
    assert taskbar.SHORTCUT_SCRIPT.name == "install_taskbar_shortcut.ps1"


def test_shortcut_path_lives_in_start_menu_programs(tmp_path: Path) -> None:
    assert taskbar.shortcut_path(tmp_path) == tmp_path / taskbar.SHORTCUT_NAME


def test_launch_spec_uses_pythonw_and_module(fake_python: Path) -> None:
    spec = taskbar.launch_spec()
    assert spec.target == str(fake_python.with_name("pythonw.exe"))
    assert spec.arguments == "-m local_language_reactor"
    assert Path(spec.working_dir) == PROJECT_ROOT
    assert Path(spec.icon).is_file()


def test_launch_spec_falls_back_to_python_exe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    python = tmp_path / "python.exe"
    python.write_bytes(b"")
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(sys, "executable", str(python))
    assert taskbar.pythonw_executable() == str(python)


def test_launch_spec_for_frozen_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = tmp_path / "LocalLanguageReactor.exe"
    exe.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    spec = taskbar.launch_spec()
    assert spec.target == str(exe)
    assert spec.arguments == ""
    assert Path(spec.working_dir) == tmp_path


def test_ensure_shortcut_skips_non_windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    calls: list[list[str]] = []
    state = taskbar.ensure_taskbar_shortcut(
        start_menu_root=tmp_path, marker_file=tmp_path / "marker.json", runner=_fake_runner(calls)
    )
    assert state == taskbar.STATE_SKIPPED
    assert calls == []


def test_ensure_shortcut_creates_and_reuses_shortcut(fake_python: Path, tmp_path: Path) -> None:
    start_menu = tmp_path / "Start Menu"
    marker = tmp_path / "data" / "taskbar_shortcut.json"
    calls: list[list[str]] = []
    runner = _fake_runner(calls)

    state = taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner)
    assert state == taskbar.STATE_CREATED
    lnk = taskbar.shortcut_path(start_menu)
    assert lnk.is_file()
    assert sorted(p.name for p in start_menu.iterdir()) == [taskbar.SHORTCUT_NAME]

    recorded = json.loads(marker.read_text(encoding="utf-8"))
    assert recorded["app_id"] == APP_ID
    assert recorded["target"] == str(fake_python.with_name("pythonw.exe"))
    assert recorded["arguments"] == "-m local_language_reactor"
    assert recorded["shortcut"] == str(lnk)

    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[0] == "powershell.exe"
    assert cmd[cmd.index("-ExecutionPolicy") + 1] == "Bypass"
    staged = Path(cmd[cmd.index("-Lnk") + 1])
    assert staged.name == taskbar.SHORTCUT_NAME
    assert staged.parent != lnk.parent  # built outside the Start Menu, then swapped in
    assert cmd[cmd.index("-AppId") + 1] == APP_ID

    # Second launch: signature matches, so PowerShell is not spawned again.
    assert taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_OK
    assert len(calls) == 1


def test_ensure_shortcut_rebuilds_when_interpreter_changes(
    fake_python: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start_menu = tmp_path / "Start Menu"
    marker = tmp_path / "marker.json"
    calls: list[list[str]] = []
    runner = _fake_runner(calls)

    assert taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_CREATED

    other = tmp_path / "other-venv"
    other.mkdir()
    (other / "python.exe").write_bytes(b"")
    (other / "pythonw.exe").write_bytes(b"")
    monkeypatch.setattr(sys, "executable", str(other / "python.exe"))

    assert taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_CREATED
    assert len(calls) == 2
    assert calls[1][calls[1].index("-Target") + 1] == str(other / "pythonw.exe")


def test_ensure_shortcut_force_rebuilds(fake_python: Path, tmp_path: Path) -> None:
    start_menu = tmp_path / "Start Menu"
    marker = tmp_path / "marker.json"
    calls: list[list[str]] = []
    runner = _fake_runner(calls)

    taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner)
    assert taskbar.ensure_taskbar_shortcut(force=True, start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_CREATED
    assert len(calls) == 2


def test_ensure_shortcut_failure_backs_off(fake_python: Path, tmp_path: Path) -> None:
    start_menu = tmp_path / "Start Menu"
    marker = tmp_path / "marker.json"
    calls: list[list[str]] = []
    runner = _fake_runner(calls, returncode=1, stdout="boom")

    assert taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_ERROR
    assert not taskbar.shortcut_path(start_menu).exists()
    recorded = json.loads(marker.read_text(encoding="utf-8"))
    assert isinstance(recorded["failed_at"], (int, float))

    # Recent failure: do not respawn PowerShell on every start-up.
    assert taskbar.ensure_taskbar_shortcut(start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_SKIPPED
    assert len(calls) == 1

    # --force retries immediately.
    assert taskbar.ensure_taskbar_shortcut(force=True, start_menu_root=start_menu, marker_file=marker, runner=runner) == taskbar.STATE_ERROR
    assert len(calls) == 2


def test_ensure_shortcut_reports_unavailable_when_builder_missing(
    fake_python: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(taskbar, "SHORTCUT_SCRIPT", tmp_path / "missing.ps1")
    calls: list[list[str]] = []
    state = taskbar.ensure_taskbar_shortcut(
        start_menu_root=tmp_path / "Start Menu", marker_file=tmp_path / "marker.json", runner=_fake_runner(calls)
    )
    assert state == taskbar.STATE_UNAVAILABLE
    assert calls == []


def test_set_app_user_model_id_is_noop_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    taskbar.set_app_user_model_id()  # must not raise

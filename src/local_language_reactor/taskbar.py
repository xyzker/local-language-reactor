"""Windows taskbar integration: AppUserModelID and a pinnable Start Menu shortcut.

When a Python app runs through ``pythonw.exe``, the shell has no shortcut identity for
it, so "Pin to taskbar" on the running window falls back to pinning the raw
``pythonw.exe`` without arguments.  Such a pin cannot relaunch the app (it just starts
an interpreter with no script).  Windows only backs a taskbar pin with a shortcut
whose ``System.AppUserModel.ID`` matches the AppUserModelID declared by the running
process, so this module keeps such a shortcut in the Start Menu:

    pythonw.exe -m local_language_reactor  (working dir = project root, app icon)

``app.main`` calls :func:`ensure_taskbar_shortcut_async` on start-up, and the
"Pin to taskbar" menu action calls :func:`ensure_taskbar_shortcut` explicitly.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from local_language_reactor.config import APP_ICON_PATH, APP_ID, APP_NAME, PROJECT_ROOT, get_app_data_dir

logger = logging.getLogger(__name__)

SHORTCUT_NAME = "Local Language Reactor.lnk"
SHORTCUT_SCRIPT = APP_ICON_PATH.parent / "install_taskbar_shortcut.ps1"
SCHEMA_VERSION = 1
FAILURE_RETRY_SECONDS = 3600.0
_CREATE_NO_WINDOW = 0x08000000

# Return values of ensure_taskbar_shortcut().
STATE_OK = "ok"  # shortcut already up to date
STATE_CREATED = "created"  # shortcut (re)built successfully
STATE_SKIPPED = "skipped"  # not Windows, or a recent failure is being backed off
STATE_UNAVAILABLE = "unavailable"  # launcher/script missing (e.g. frozen without assets)
STATE_ERROR = "error"  # PowerShell builder failed


@dataclass(frozen=True)
class LaunchSpec:
    """How a taskbar shortcut should relaunch the application."""

    target: str
    arguments: str
    working_dir: str
    icon: str


def set_app_user_model_id(app_id: str = APP_ID) -> None:
    """Give the process an explicit AUMID so the taskbar groups it as our own app.

    Must be called before the first window is shown.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:  # pragma: no cover - shell API is best effort
        logger.debug("SetCurrentProcessExplicitAppUserModelID failed", exc_info=True)


def pythonw_executable() -> str:
    """Return a windowless interpreter for the current environment when possible."""
    exe = sys.executable or ""
    if not exe:
        return ""
    if os.path.basename(exe).lower() == "python.exe":
        candidate = os.path.join(os.path.dirname(exe), "pythonw.exe")
        if os.path.isfile(candidate):
            return candidate
    return exe


def launch_spec() -> LaunchSpec:
    """Describe the command that should be stored in the taskbar shortcut."""
    if getattr(sys, "frozen", False):  # PyInstaller / cx_Freeze style build
        exe = sys.executable or ""
        return LaunchSpec(
            target=exe,
            arguments="",
            working_dir=str(Path(exe).parent),
            icon=str(APP_ICON_PATH),
        )
    return LaunchSpec(
        target=pythonw_executable(),
        arguments="-m local_language_reactor",
        working_dir=str(PROJECT_ROOT),
        icon=str(APP_ICON_PATH),
    )


def start_menu_programs_dir() -> Path:
    """Return the current user's Start Menu "Programs" folder."""
    appdata = os.environ.get("APPDATA") or str(Path.home())
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"


def shortcut_path(start_menu_root: Path | str | None = None) -> Path:
    """Return the Start Menu path of the pinnable application shortcut."""
    root = Path(start_menu_root) if start_menu_root is not None else start_menu_programs_dir()
    return root / SHORTCUT_NAME


def marker_path() -> Path:
    return get_app_data_dir() / "taskbar_shortcut.json"


def _desired_signature(lnk: Path, spec: LaunchSpec) -> dict[str, object]:
    return {
        "schema": SCHEMA_VERSION,
        "shortcut": str(lnk),
        "target": spec.target,
        "arguments": spec.arguments,
        "working_dir": spec.working_dir,
        "icon": spec.icon,
        "app_id": APP_ID,
        "name": APP_NAME,
    }


def _read_marker(path: Path) -> dict[str, object] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_marker(path: Path, data: dict[str, object] | None) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is None:
            path.unlink(missing_ok=True)
            return
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except OSError:
        logger.debug("Cannot write taskbar shortcut marker %s", path, exc_info=True)


def _powershell_command(script: Path, lnk: Path, spec: LaunchSpec) -> list[str]:
    return [
        "powershell.exe",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-Lnk",
        str(lnk),
        "-Target",
        spec.target,
        "-Arguments",
        spec.arguments,
        "-WorkingDir",
        spec.working_dir,
        "-Icon",
        spec.icon,
        "-AppId",
        APP_ID,
        "-Description",
        f"{APP_NAME} - 本地英语学习播放器",
    ]


def ensure_taskbar_shortcut(
    force: bool = False,
    *,
    start_menu_root: Path | str | None = None,
    marker_file: Path | str | None = None,
    runner=None,
) -> str:
    """Create/refresh the Start Menu shortcut matching the app's AUMID.

    Cheap on the happy path: a JSON signature check skips PowerShell entirely once
    the shortcut exists and still points at the current interpreter/icon.
    """
    if sys.platform != "win32":
        return STATE_SKIPPED

    lnk = shortcut_path(start_menu_root)
    marker = Path(marker_file) if marker_file is not None else marker_path()
    spec = launch_spec()
    desired = _desired_signature(lnk, spec)
    recorded = _read_marker(marker)

    if not force:
        if lnk.is_file() and recorded == desired:
            return STATE_OK
        failed_at = recorded.get("failed_at") if recorded else None
        if isinstance(failed_at, (int, float)) and time.time() - failed_at < FAILURE_RETRY_SECONDS:
            return STATE_SKIPPED

    if not spec.target or not Path(spec.target).is_file() or not SHORTCUT_SCRIPT.is_file():
        logger.warning("Taskbar shortcut unavailable (target=%r, script=%s)", spec.target, SHORTCUT_SCRIPT)
        return STATE_UNAVAILABLE

    try:
        lnk.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return STATE_ERROR

    run = runner or subprocess.run
    try:
        # Build in a temporary folder first and swap the finished .lnk in, so quitting
        # mid-build can never leave a half-written file in the Start Menu.
        with tempfile.TemporaryDirectory(prefix="llr-shortcut-", ignore_cleanup_errors=True) as tmp_dir:
            tmp_lnk = Path(tmp_dir) / SHORTCUT_NAME
            try:
                result = run(
                    _powershell_command(SHORTCUT_SCRIPT, tmp_lnk, spec),
                    capture_output=True,
                    text=True,
                    timeout=90,
                    creationflags=_CREATE_NO_WINDOW,
                )
            except (OSError, subprocess.SubprocessError):
                logger.warning("Taskbar shortcut builder failed to run", exc_info=True)
                _write_marker(marker, {"failed_at": time.time()})
                return STATE_ERROR

            stdout = (result.stdout or "").strip()
            if result.returncode != 0 or f"OK:{APP_ID}" not in stdout:
                logger.warning(
                    "Taskbar shortcut builder failed (rc=%s): %s %s",
                    result.returncode,
                    stdout,
                    (result.stderr or "").strip(),
                )
                _write_marker(marker, {"failed_at": time.time()})
                return STATE_ERROR

            if not tmp_lnk.is_file():
                logger.warning("Taskbar shortcut builder did not produce %s", tmp_lnk)
                _write_marker(marker, {"failed_at": time.time()})
                return STATE_ERROR

            try:
                os.replace(tmp_lnk, lnk)
            except OSError:
                # TEMP on another volume: fall back to a copy.
                shutil.copyfile(tmp_lnk, lnk)
                tmp_lnk.unlink(missing_ok=True)
    except OSError:
        logger.warning("Cannot move taskbar shortcut into the Start Menu", exc_info=True)
        _write_marker(marker, {"failed_at": time.time()})
        return STATE_ERROR

    _write_marker(marker, desired)
    logger.info("Registered taskbar shortcut: %s", lnk)
    return STATE_CREATED


def ensure_taskbar_shortcut_async() -> threading.Thread:
    """Run the shortcut check in a daemon thread so start-up stays snappy."""

    def _worker() -> None:
        try:
            ensure_taskbar_shortcut()
        except Exception:  # pragma: no cover - never break app start-up
            logger.debug("Background taskbar shortcut registration failed", exc_info=True)

    thread = threading.Thread(target=_worker, name="taskbar-shortcut", daemon=True)
    thread.start()
    return thread


def reveal_shortcut(lnk: Path | str | None = None) -> None:
    """Open Explorer with the Start Menu shortcut selected."""
    path = Path(lnk) if lnk is not None else shortcut_path()
    try:
        subprocess.Popen(["explorer", "/select,", str(path)])
    except OSError:
        logger.debug("Cannot open Explorer at %s", path, exc_info=True)


def main(argv: list[str] | None = None) -> int:
    """CLI helper: ``python -m local_language_reactor.taskbar [--force]``."""
    args = list(sys.argv[1:] if argv is None else argv)
    state = ensure_taskbar_shortcut(force="--force" in args)
    print(f"state: {state}")
    print(f"shortcut: {shortcut_path()}")
    print(f"launch: {launch_spec()}")
    return 0 if state in (STATE_OK, STATE_CREATED, STATE_SKIPPED) else 1


if __name__ == "__main__":  # pragma: no cover - manual helper
    raise SystemExit(main())

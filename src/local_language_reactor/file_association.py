"""Per-user Windows file associations for Local Language Reactor.

Windows 10/11 intentionally blocks applications from silently changing the
user's default file handlers (``UserChoice`` is protected by UCPD and a hash).
What an application *can* do is register itself as a supported handler:

* a ProgID with ``shell\\open\\command`` pointing at this player,
* ``OpenWithProgids`` entries for every supported video extension,
* ``RegisteredApplications`` + ``Capabilities`` so Windows Settings lists the
  player under "Default apps",
* a per-user Explorer context-menu verb ("用 Local Language Reactor 打开").

After registration the only supported way to become the default is the Windows
Default Apps settings UI, which :func:`open_default_apps_settings` opens
directly on this app's page on Windows 11.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import quote

from local_language_reactor import taskbar
from local_language_reactor.config import (
    APP_ICON_PATH,
    APP_NAME,
    MEDIA_EXTENSIONS,
    get_app_data_dir,
)

try:  # pragma: no cover - import availability depends on the platform
    import winreg
except ImportError:  # pragma: no cover - non-Windows
    winreg = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PROGID = "LocalLanguageReactor.Video.1"
REGISTERED_APP_NAME = APP_NAME
CAPABILITIES_KEY = r"Software\LocalLanguageReactor\Capabilities"
PROGID_KEY = rf"Software\Classes\{PROGID}"
REGISTERED_APPLICATIONS_KEY = r"Software\RegisteredApplications"
FILE_EXTENSIONS_KEY = r"Software\Microsoft\Windows\CurrentVersion\Explorer\FileExts"
CONTEXT_MENU_LABEL = "用 Local Language Reactor 打开"
VIDEO_TYPE_LABEL = "Local Language Reactor 媒体文件"
APP_DESCRIPTION = "本地英语 / 日语学习播放器（视频与音乐播放、交互字幕、查词、歌词下载与字幕生成）"
SCHEMA_VERSION = 1

SHCNE_ASSOCCHANGED = 0x08000000
SHCNF_IDLIST = 0x0000

# Return values of ensure_file_associations().
STATE_OK = "ok"  # already registered with the current command/icon
STATE_REGISTERED = "registered"  # (re)registered successfully
STATE_REMOVED = "removed"  # unregistered successfully
STATE_SKIPPED = "skipped"  # not Windows
STATE_UNAVAILABLE = "unavailable"  # launcher path missing
STATE_ERROR = "error"  # registry write failed


@dataclass(frozen=True)
class AssociationSpec:
    """Snapshot of everything written to the registry for one registration."""

    extensions: tuple[str, ...]
    command: str
    icon: str
    target: str
    arguments: str

    def signature(self) -> dict[str, object]:
        return {
            "schema": SCHEMA_VERSION,
            "app_name": REGISTERED_APP_NAME,
            "prog_id": PROGID,
            "capabilities_key": CAPABILITIES_KEY,
            "extensions": list(self.extensions),
            "command": self.command,
            "icon": self.icon,
            "target": self.target,
            "arguments": self.arguments,
        }


def normalize_extension(ext: str) -> str:
    value = str(ext).strip().lower()
    if not value:
        return ""
    if not value.startswith("."):
        value = "." + value
    return value


def supported_extensions(extensions: Iterable[str] | None = None) -> tuple[str, ...]:
    source = MEDIA_EXTENSIONS if extensions is None else extensions
    result: list[str] = []
    for raw in source:
        ext = normalize_extension(raw)
        if ext and ext not in result:
            result.append(ext)
    return tuple(result)


def build_open_command(spec: taskbar.LaunchSpec) -> str:
    """Build the shell ``open`` command with ``%1`` for the selected video."""
    parts = [f'"{spec.target}"']
    arguments = spec.arguments.strip()
    if arguments:
        parts.append(arguments)
    parts.append('"%1"')
    return " ".join(parts)


def _icon_reference(spec: taskbar.LaunchSpec, icon_path: Path | str | None = None) -> str:
    icon = Path(icon_path) if icon_path is not None else APP_ICON_PATH
    if icon.is_file():
        return f"{icon},0"
    if spec.target and Path(spec.target).is_file():
        return f"{spec.target},0"
    return f"{icon},0"


def build_association_spec(
    spec: taskbar.LaunchSpec | None = None,
    *,
    extensions: Iterable[str] | None = None,
    icon_path: Path | str | None = None,
) -> AssociationSpec:
    launch = spec or taskbar.launch_spec()
    return AssociationSpec(
        extensions=supported_extensions(extensions),
        command=build_open_command(launch),
        icon=_icon_reference(launch, icon_path),
        target=launch.target,
        arguments=launch.arguments,
    )


def default_marker_path() -> Path:
    return get_app_data_dir() / "file_associations.json"


def _read_marker(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_marker(path: Path, data: dict[str, Any] | None) -> None:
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
        logger.debug("Cannot write file association marker %s", path, exc_info=True)


def _require_registry():
    if winreg is None:
        raise OSError("winreg is only available on Windows")
    return winreg


def _set_value(reg, hive, key_path: str, name: str, value: Any, kind: int) -> None:
    with reg.CreateKeyEx(hive, key_path, 0, reg.KEY_WRITE) as key:
        reg.SetValueEx(key, name, 0, kind, value)


def _query_value(reg, hive, key_path: str, name: str) -> tuple[Any, int] | None:
    try:
        with reg.OpenKey(hive, key_path, 0, reg.KEY_READ) as key:
            value, kind = reg.QueryValueEx(key, name)
            return value, kind
    except FileNotFoundError:
        return None


def _value_matches(reg, hive, key_path: str, name: str, expected: Any) -> bool:
    got = _query_value(reg, hive, key_path, name)
    return got is not None and got[0] == expected


def _value_exists(reg, hive, key_path: str, name: str) -> bool:
    return _query_value(reg, hive, key_path, name) is not None


def _delete_value(reg, hive, key_path: str, name: str) -> None:
    try:
        with reg.OpenKey(hive, key_path, 0, reg.KEY_WRITE) as key:
            reg.DeleteValue(key, name)
    except FileNotFoundError:
        return
    except OSError:
        logger.debug("Cannot delete registry value %s\\%s", key_path, name, exc_info=True)


def _delete_tree(reg, hive, key_path: str) -> None:
    try:
        with reg.OpenKey(hive, key_path, 0, reg.KEY_READ | reg.KEY_WRITE) as key:
            subkeys: list[str] = []
            index = 0
            while True:
                try:
                    subkeys.append(reg.EnumKey(key, index))
                    index += 1
                except OSError:
                    break
            values: list[str] = []
            index = 0
            while True:
                try:
                    values.append(reg.EnumValue(key, index)[0])
                    index += 1
                except OSError:
                    break
            for name in values:
                try:
                    reg.DeleteValue(key, name)
                except OSError:
                    pass
    except FileNotFoundError:
        return
    except OSError:
        logger.debug("Cannot open registry key for deletion: %s", key_path, exc_info=True)
        return

    for subkey in subkeys:
        _delete_tree(reg, hive, f"{key_path}\\{subkey}")

    try:
        reg.DeleteKey(hive, key_path)
    except FileNotFoundError:
        pass
    except OSError:
        logger.debug("Cannot delete registry key %s", key_path, exc_info=True)


def _context_menu_key(ext: str) -> str:
    return rf"Software\Classes\SystemFileAssociations\{ext}\shell\LocalLanguageReactor"


def _open_with_key(ext: str) -> str:
    return rf"Software\Classes\{ext}\OpenWithProgids"


def _apply_registration(reg, assoc: AssociationSpec) -> None:
    hive = reg.HKEY_CURRENT_USER
    sz = reg.REG_SZ
    none = reg.REG_NONE

    # ProgID describing how to launch one video file.
    _set_value(reg, hive, PROGID_KEY, "", VIDEO_TYPE_LABEL, sz)
    # Explorer reads the file icon from the DefaultIcon *subkey*'s default
    # value. A value named "DefaultIcon" on the ProgID key itself is ignored,
    # which made Explorer fall back to the icon of pythonw.exe.
    _set_value(reg, hive, rf"{PROGID_KEY}\DefaultIcon", "", assoc.icon, sz)
    _delete_value(reg, hive, PROGID_KEY, "DefaultIcon")  # legacy misplaced value
    _set_value(reg, hive, rf"{PROGID_KEY}\shell\open\command", "", assoc.command, sz)
    _set_value(reg, hive, rf"{PROGID_KEY}\Application", "ApplicationName", APP_NAME, sz)
    _set_value(reg, hive, rf"{PROGID_KEY}\Application", "ApplicationIcon", assoc.icon, sz)

    # Windows Settings > Apps > Default apps reads RegisteredApplications + Capabilities.
    _set_value(reg, hive, CAPABILITIES_KEY, "ApplicationName", APP_NAME, sz)
    _set_value(reg, hive, CAPABILITIES_KEY, "ApplicationDescription", APP_DESCRIPTION, sz)
    _set_value(reg, hive, CAPABILITIES_KEY, "ApplicationIcon", assoc.icon, sz)
    _set_value(reg, hive, REGISTERED_APPLICATIONS_KEY, REGISTERED_APP_NAME, CAPABILITIES_KEY, sz)
    for ext in assoc.extensions:
        _set_value(reg, hive, rf"{CAPABILITIES_KEY}\FileAssociations", ext, PROGID, sz)

    for ext in assoc.extensions:
        # Candidate handler for "Open with" / "Choose another app".
        _set_value(reg, hive, _open_with_key(ext), PROGID, b"", none)
        # Classic Explorer context-menu verb. On Windows 11 it lives under
        # "Show more options" (显示更多选项).
        menu_key = _context_menu_key(ext)
        _set_value(reg, hive, menu_key, "", CONTEXT_MENU_LABEL, sz)
        _set_value(reg, hive, menu_key, "Icon", assoc.icon, sz)
        _set_value(reg, hive, rf"{menu_key}\command", "", assoc.command, sz)


def _registration_present(reg, assoc: AssociationSpec) -> bool:
    hive = reg.HKEY_CURRENT_USER
    if not _value_matches(reg, hive, REGISTERED_APPLICATIONS_KEY, REGISTERED_APP_NAME, CAPABILITIES_KEY):
        return False
    if not _value_matches(reg, hive, CAPABILITIES_KEY, "ApplicationName", APP_NAME):
        return False
    if not _value_matches(reg, hive, CAPABILITIES_KEY, "ApplicationIcon", assoc.icon):
        return False
    if not _value_matches(reg, hive, rf"{PROGID_KEY}\DefaultIcon", "", assoc.icon):
        return False
    if not _value_matches(reg, hive, rf"{PROGID_KEY}\shell\open\command", "", assoc.command):
        return False
    for ext in assoc.extensions:
        if not _value_matches(reg, hive, rf"{CAPABILITIES_KEY}\FileAssociations", ext, PROGID):
            return False
        if not _value_exists(reg, hive, _open_with_key(ext), PROGID):
            return False
        menu_key = _context_menu_key(ext)
        if not _value_matches(reg, hive, menu_key, "", CONTEXT_MENU_LABEL):
            return False
        if not _value_matches(reg, hive, rf"{menu_key}\command", "", assoc.command):
            return False
    return True


def _notify_associations_changed() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, None, None)
    except Exception:  # pragma: no cover - best-effort shell refresh
        logger.debug("SHChangeNotify(SHCNE_ASSOCCHANGED) failed", exc_info=True)


def ensure_file_associations(
    force: bool = False,
    *,
    extensions: Iterable[str] | None = None,
    marker_file: Path | str | None = None,
    icon_path: Path | str | None = None,
    spec: taskbar.LaunchSpec | None = None,
    registry=None,
    notify: bool = True,
) -> str:
    """Register this player as a candidate handler for supported video/audio formats.

    Idempotent and cheap on the happy path: existing registry values are checked
    before writing, and missing/stale values are repaired. Never touches
    ``UserChoice`` or the user's actual default app.
    """
    if sys.platform != "win32":
        return STATE_SKIPPED

    try:
        reg = registry if registry is not None else _require_registry()
    except OSError:
        logger.warning("File association registry unavailable", exc_info=True)
        return STATE_ERROR

    assoc = build_association_spec(spec, extensions=extensions, icon_path=icon_path)
    if not assoc.extensions:
        logger.warning("No media extensions to register")
        return STATE_ERROR
    if not assoc.target or not Path(assoc.target).is_file():
        logger.warning("File association launcher unavailable (target=%r)", assoc.target)
        return STATE_UNAVAILABLE

    marker = Path(marker_file) if marker_file is not None else default_marker_path()
    desired = assoc.signature()
    try:
        if not force and _registration_present(reg, assoc):
            if _read_marker(marker) != desired:
                _write_marker(marker, desired)
            return STATE_OK
        _apply_registration(reg, assoc)
    except OSError:
        logger.warning("Cannot write file association registry entries", exc_info=True)
        return STATE_ERROR

    _write_marker(marker, desired)
    if notify:
        _notify_associations_changed()
    logger.info("Registered file associations for %d media formats (ProgID=%s)", len(assoc.extensions), PROGID)
    return STATE_REGISTERED


def unregister_file_associations(
    *,
    extensions: Iterable[str] | None = None,
    marker_file: Path | str | None = None,
    registry=None,
    notify: bool = True,
) -> str:
    """Remove only the registry entries created by :func:`ensure_file_associations`."""
    if sys.platform != "win32":
        return STATE_SKIPPED

    try:
        reg = registry if registry is not None else _require_registry()
    except OSError:
        logger.warning("File association registry unavailable", exc_info=True)
        return STATE_ERROR

    exts = supported_extensions(extensions)
    hive = reg.HKEY_CURRENT_USER
    try:
        for ext in exts:
            _delete_value(reg, hive, _open_with_key(ext), PROGID)
            _delete_tree(reg, hive, _context_menu_key(ext))
        _delete_value(reg, hive, REGISTERED_APPLICATIONS_KEY, REGISTERED_APP_NAME)
        _delete_tree(reg, hive, PROGID_KEY)
        _delete_tree(reg, hive, r"Software\LocalLanguageReactor")
    except OSError:
        logger.warning("Cannot remove file association registry entries", exc_info=True)
        return STATE_ERROR

    marker = Path(marker_file) if marker_file is not None else default_marker_path()
    _write_marker(marker, None)
    if notify:
        _notify_associations_changed()
    logger.info("Removed Local Language Reactor file associations")
    return STATE_REMOVED


def ensure_file_associations_async() -> threading.Thread:
    """Register associations in a daemon thread so app start-up stays instant."""

    def _worker() -> None:
        try:
            ensure_file_associations()
        except Exception:  # pragma: no cover - never break app start-up
            logger.debug("Background file association registration failed", exc_info=True)

    thread = threading.Thread(target=_worker, name="file-associations", daemon=True)
    thread.start()
    return thread


def current_default_progid(extension: str, *, registry=None) -> str:
    """Best-effort lookup of the ProgID currently handling ``extension``."""
    ext = normalize_extension(extension)
    if not ext:
        return ""
    if registry is None and sys.platform != "win32":
        return ""
    try:
        reg = registry if registry is not None else _require_registry()
    except OSError:
        return ""
    hive = reg.HKEY_CURRENT_USER
    candidates = (
        (hive, rf"{FILE_EXTENSIONS_KEY}\{ext}\UserChoice", "ProgId"),
        (hive, rf"Software\Classes\{ext}", ""),
        (reg.HKEY_CLASSES_ROOT, ext, ""),
    )
    for candidate_hive, key_path, name in candidates:
        got = _query_value(reg, candidate_hive, key_path, name)
        if got is not None and isinstance(got[0], str) and got[0].strip():
            return got[0].strip()
    return ""


def is_default_for(extension: str, *, registry=None) -> bool:
    return current_default_progid(extension, registry=registry).lower() == PROGID.lower()


def default_status(
    extensions: Iterable[str] | None = None,
    *,
    registry=None,
) -> dict[str, bool]:
    """Return ``{extension: is_our_player_default}`` for the supported formats."""
    exts = supported_extensions(extensions)
    reg = registry
    if reg is None and sys.platform == "win32":
        try:
            reg = _require_registry()
        except OSError:
            reg = None
    if reg is None:
        return {ext: False for ext in exts}
    return {ext: is_default_for(ext, registry=reg) for ext in exts}


def default_apps_settings_url(build_number: int | None = None) -> str:
    """Deep link to this app's page in Windows Default Apps when supported."""
    if build_number is None:
        try:
            build_number = sys.getwindowsversion().build
        except AttributeError:
            build_number = 0
    base = "ms-settings:defaultapps"
    if build_number >= 22000:  # Windows 11 21H2+ with the 2023-04 cumulative update
        return f"{base}?registeredAppUser={quote(REGISTERED_APP_NAME, safe='')}"
    return base


def open_default_apps_settings(build_number: int | None = None) -> bool:
    """Open Windows Settings on this app's Default Apps page (or the generic page)."""
    if sys.platform != "win32":
        return False
    urls = [default_apps_settings_url(build_number), "ms-settings:defaultapps"]
    for url in urls:
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return True
        except OSError:
            continue
    return False


_CLI_USAGE = """Usage: python -m local_language_reactor.file_association [options]

Options:
  --force             Re-write registry entries even if they already look current.
  --status            Show whether each supported video format uses this player.
  --unregister        Remove the file-association entries added by this app.
  --open-settings     Open Windows Settings on this app's Default Apps page.
  -h, --help          Show this help.
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "-h" in args or "--help" in args:
        print(_CLI_USAGE)
        return 0

    if "--status" in args:
        print(f"progid: {PROGID}")
        print(f"registered_app: {REGISTERED_APP_NAME}")
        print(f"command: {build_open_command(taskbar.launch_spec())}")
        statuses = default_status()
        for ext, is_default in statuses.items():
            print(f"{ext}: {'default' if is_default else 'not default'}")
        print(f"settings_url: {default_apps_settings_url()}")
        return 0

    if "--unregister" in args:
        state = unregister_file_associations()
        print(f"state: {state}")
        return 0 if state in (STATE_REMOVED, STATE_SKIPPED) else 1

    force = "--force" in args or "--register" in args
    state = ensure_file_associations(force=force)
    print(f"state: {state}")
    print(f"progid: {PROGID}")
    print(f"command: {build_open_command(taskbar.launch_spec())}")
    statuses = default_status()
    print("defaults: " + ", ".join(f"{ext}={'yes' if ok else 'no'}" for ext, ok in statuses.items()))
    if state not in (STATE_OK, STATE_REGISTERED, STATE_SKIPPED):
        return 1
    if "--open-settings" in args:
        url = default_apps_settings_url()
        print(f"settings_url: {url}")
        if not open_default_apps_settings():
            print("无法自动打开 Windows 默认应用设置，请手动打开：设置 > 应用 > 默认应用")
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - manual helper
    raise SystemExit(main())

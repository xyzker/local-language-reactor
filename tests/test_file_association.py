"""Tests for Windows per-user file association registration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from local_language_reactor import file_association as fa
from local_language_reactor import taskbar
from local_language_reactor.config import APP_NAME, VIDEO_EXTENSIONS


class FakeKey:
    def __init__(self, reg: "FakeWinreg", hive: str, path: str) -> None:
        self.reg = reg
        self.hive = hive
        self.path = reg._norm_path(path)

    def __enter__(self) -> "FakeKey":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class FakeWinreg:
    """In-memory subset of winreg used by file_association."""

    HKEY_CURRENT_USER = "HKCU"
    HKEY_CLASSES_ROOT = "HKCR"
    KEY_READ = 0x20019
    KEY_WRITE = 0x20006
    KEY_SET_VALUE = 0x0002
    REG_SZ = 1
    REG_NONE = 0
    REG_DWORD = 4

    def __init__(self) -> None:
        # (hive, lower-cased path) -> {value name: (value, kind)}
        self.keys: dict[tuple[str, str], dict[str, tuple[object, int]]] = {}

    @staticmethod
    def _norm_path(path: str) -> str:
        return path.strip("\\").lower()

    def _key_id(self, hive: str, path: str) -> tuple[str, str]:
        return hive, self._norm_path(path)

    def _ensure_key(self, hive: str, path: str) -> tuple[str, str]:
        parts = self._norm_path(path).split("\\")
        for i in range(1, len(parts) + 1):
            self.keys.setdefault((hive, "\\".join(parts[:i])), {})
        return hive, "\\".join(parts)

    def CreateKeyEx(self, hive: str, path: str, reserved: int = 0, access: int = 0) -> FakeKey:
        self._ensure_key(hive, path)
        return FakeKey(self, hive, path)

    def OpenKey(self, hive: str, path: str, reserved: int = 0, access: int = 0) -> FakeKey:
        key_id = self._key_id(hive, path)
        if key_id not in self.keys:
            raise FileNotFoundError(path)
        return FakeKey(self, hive, path)

    def SetValueEx(self, key: FakeKey, name: str, reserved: int, kind: int, value: object) -> None:
        self.keys[(key.hive, key.path)][name] = (value, kind)

    def QueryValueEx(self, key: FakeKey, name: str) -> tuple[object, int]:
        values = self.keys.get((key.hive, key.path))
        if values is None or name not in values:
            raise FileNotFoundError(name)
        return values[name]

    def DeleteValue(self, key: FakeKey, name: str) -> None:
        values = self.keys.get((key.hive, key.path))
        if values is None or name not in values:
            raise FileNotFoundError(name)
        del values[name]

    def EnumKey(self, key: FakeKey, index: int) -> str:
        prefix = key.path + "\\"
        children = sorted(
            {
                path[len(prefix):].split("\\")[0]
                for (hive, path) in self.keys
                if hive == key.hive and path.startswith(prefix)
            }
        )
        if index >= len(children):
            raise OSError("no more subkeys")
        return children[index]

    def EnumValue(self, key: FakeKey, index: int) -> tuple[str, object, int]:
        items = sorted(self.keys.get((key.hive, key.path), {}).items())
        if index >= len(items):
            raise OSError("no more values")
        name, (value, kind) = items[index]
        return name, value, kind

    def DeleteKey(self, hive: str, path: str) -> None:
        key_id = self._key_id(hive, path)
        if key_id not in self.keys:
            raise FileNotFoundError(path)
        prefix = key_id[1] + "\\"
        if any(h == hive and p.startswith(prefix) for (h, p) in self.keys):
            raise OSError("key has subkeys")
        del self.keys[key_id]

    # Test helpers ---------------------------------------------------------
    def value(self, path: str, name: str = "", hive: str = "HKCU") -> tuple[object, int] | None:
        return self.keys.get(self._key_id(hive, path), {}).get(name)

    def set_value(
        self,
        path: str,
        name: str,
        value: object,
        kind: int | None = None,
        hive: str = "HKCU",
    ) -> None:
        key_id = self._ensure_key(hive, path)
        self.keys[key_id][name] = (value, self.REG_SZ if kind is None else kind)

    def delete_value(self, path: str, name: str, hive: str = "HKCU") -> None:
        self.keys[self._key_id(hive, path)].pop(name, None)

    def has_key(self, path: str, hive: str = "HKCU") -> bool:
        return self._key_id(hive, path) in self.keys


@pytest.fixture()
def association_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "platform", "win32")
    target = tmp_path / "pythonw.exe"
    target.write_bytes(b"")
    icon = tmp_path / "app_icon.ico"
    icon.write_bytes(b"")
    spec = taskbar.LaunchSpec(
        target=str(target),
        arguments="-m local_language_reactor",
        working_dir=str(tmp_path),
        icon=str(icon),
    )
    return {
        "reg": FakeWinreg(),
        "spec": spec,
        "target": target,
        "icon": icon,
        "marker": tmp_path / "file_associations.json",
        "extensions": (".mp4", ".mkv"),
    }


def _register(env, **kwargs) -> str:
    return fa.ensure_file_associations(
        extensions=env["extensions"],
        marker_file=env["marker"],
        icon_path=env["icon"],
        spec=env["spec"],
        registry=env["reg"],
        notify=False,
        **kwargs,
    )


def test_video_extension_list_is_shared_and_clean() -> None:
    assert ".mp4" in VIDEO_EXTENSIONS
    assert ".mkv" in VIDEO_EXTENSIONS
    assert all(ext == ext.lower() and ext.startswith(".") for ext in VIDEO_EXTENSIONS)
    assert len(set(VIDEO_EXTENSIONS)) == len(VIDEO_EXTENSIONS)
    assert fa.supported_extensions(["MP4", ".mp4", ".MKV", ""]) == (".mp4", ".mkv")


def test_build_open_command_quotes_target_and_file() -> None:
    spec = taskbar.LaunchSpec(
        target=r"C:\Program Files\LLR\pythonw.exe",
        arguments="-m local_language_reactor",
        working_dir=r"C:\Program Files\LLR",
        icon="",
    )
    assert fa.build_open_command(spec) == '"C:\\Program Files\\LLR\\pythonw.exe" -m local_language_reactor "%1"'
    frozen = taskbar.LaunchSpec(
        target=r"C:\Program Files\LLR\LocalLanguageReactor.exe",
        arguments="",
        working_dir=r"C:\Program Files\LLR",
        icon="",
    )
    assert fa.build_open_command(frozen) == '"C:\\Program Files\\LLR\\LocalLanguageReactor.exe" "%1"'


def test_register_writes_progid_openwith_context_menu_and_capabilities(association_env) -> None:
    env = association_env
    reg: FakeWinreg = env["reg"]
    command = f'"{env["target"]}" -m local_language_reactor "%1"'

    assert _register(env, force=True) == fa.STATE_REGISTERED

    # ProgID open command + icon.
    assert reg.value(fa.PROGID_KEY, "")[0] == fa.VIDEO_TYPE_LABEL
    # Explorer only honours DefaultIcon as a subkey with a default value.
    assert reg.value(rf"{fa.PROGID_KEY}\DefaultIcon", "")[0] == f"{env['icon']},0"
    assert reg.value(fa.PROGID_KEY, "DefaultIcon") is None
    assert reg.value(rf"{fa.PROGID_KEY}\shell\open\command", "")[0] == command
    assert reg.value(fa.CAPABILITIES_KEY, "ApplicationName")[0] == APP_NAME
    assert reg.value(fa.REGISTERED_APPLICATIONS_KEY, fa.REGISTERED_APP_NAME)[0] == fa.CAPABILITIES_KEY

    for ext in env["extensions"]:
        assert reg.value(rf"{fa.CAPABILITIES_KEY}\FileAssociations", ext)[0] == fa.PROGID
        # Candidate handler in the "Open with" list (REG_NONE empty value).
        open_with = reg.value(rf"Software\Classes\{ext}\OpenWithProgids", fa.PROGID)
        assert open_with == (b"", FakeWinreg.REG_NONE)
        menu_key = rf"Software\Classes\SystemFileAssociations\{ext}\shell\LocalLanguageReactor"
        assert reg.value(menu_key, "")[0] == fa.CONTEXT_MENU_LABEL
        assert reg.value(menu_key, "Icon")[0] == f"{env['icon']},0"
        assert reg.value(rf"{menu_key}\command", "")[0] == command

    assert env["marker"].is_file()

    # Registered state is detected, so a second call avoids rewriting.
    assert _register(env) == fa.STATE_OK
    assert _register(env, force=True) == fa.STATE_REGISTERED


def test_register_skips_non_windows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert (
        fa.ensure_file_associations(
            force=True,
            extensions=(".mp4",),
            marker_file=tmp_path / "marker.json",
            registry=FakeWinreg(),
            notify=False,
        )
        == fa.STATE_SKIPPED
    )


def test_register_reports_missing_launcher(association_env, tmp_path: Path) -> None:
    env = association_env
    missing = taskbar.LaunchSpec(
        target=str(tmp_path / "missing-pythonw.exe"),
        arguments="-m local_language_reactor",
        working_dir=str(tmp_path),
        icon=str(env["icon"]),
    )
    state = fa.ensure_file_associations(
        force=True,
        extensions=env["extensions"],
        marker_file=env["marker"],
        icon_path=env["icon"],
        spec=missing,
        registry=env["reg"],
        notify=False,
    )
    assert state == fa.STATE_UNAVAILABLE


def test_register_heals_missing_openwith_entry(association_env) -> None:
    env = association_env
    reg: FakeWinreg = env["reg"]
    assert _register(env) == fa.STATE_REGISTERED

    reg.delete_value(rf"Software\Classes\.mp4\OpenWithProgids", fa.PROGID)
    assert _register(env) == fa.STATE_REGISTERED
    assert reg.value(rf"Software\Classes\.mp4\OpenWithProgids", fa.PROGID) is not None


def test_register_heals_legacy_defaulticon_value(association_env) -> None:
    env = association_env
    reg: FakeWinreg = env["reg"]
    # Older builds wrote DefaultIcon as a value on the ProgID key; Explorer
    # ignored it and showed pythonw.exe's icon instead. Registration must
    # notice this and rewrite the proper DefaultIcon subkey.
    reg.set_value(fa.PROGID_KEY, "DefaultIcon", f"{env['icon']},0")

    assert _register(env) == fa.STATE_REGISTERED
    assert reg.value(rf"{fa.PROGID_KEY}\DefaultIcon", "")[0] == f"{env['icon']},0"
    assert reg.value(fa.PROGID_KEY, "DefaultIcon") is None


def test_unregister_removes_only_our_entries(association_env) -> None:
    env = association_env
    reg: FakeWinreg = env["reg"]
    # Pre-existing third-party associations must survive.
    reg.set_value(r"Software\Classes\.mp4", "", "PotPlayerMini64.mp4")
    reg.set_value(r"Software\Classes\.mp4\OpenWithProgids", "Other.ProgID", b"", FakeWinreg.REG_NONE)
    reg.set_value(r"Software\Classes\SystemFileAssociations\.mp4\shell\OtherApp", "", "Other")

    assert _register(env) == fa.STATE_REGISTERED
    assert fa.unregister_file_associations(
        extensions=env["extensions"],
        marker_file=env["marker"],
        registry=reg,
        notify=False,
    ) == fa.STATE_REMOVED

    assert reg.value(r"Software\Classes\.mp4", "")[0] == "PotPlayerMini64.mp4"
    assert reg.value(r"Software\Classes\.mp4\OpenWithProgids", "Other.ProgID") is not None
    assert reg.value(r"Software\Classes\.mp4\OpenWithProgids", fa.PROGID) is None
    assert reg.has_key(r"Software\Classes\LocalLanguageReactor.Video.1") is False
    assert reg.has_key(rf"Software\Classes\SystemFileAssociations\.mp4\shell\LocalLanguageReactor") is False
    assert reg.has_key(rf"Software\Classes\SystemFileAssociations\.mp4\shell\OtherApp") is True
    assert reg.value(fa.REGISTERED_APPLICATIONS_KEY, fa.REGISTERED_APP_NAME) is None
    assert reg.has_key(fa.CAPABILITIES_KEY) is False
    assert not env["marker"].exists()


def test_current_default_progid_and_status(association_env) -> None:
    env = association_env
    reg: FakeWinreg = env["reg"]
    user_choice = rf"{fa.FILE_EXTENSIONS_KEY}\.mp4\UserChoice"
    reg.set_value(user_choice, "ProgId", fa.PROGID)
    # UserChoice wins over the extension's default value.
    reg.set_value(rf"{fa.FILE_EXTENSIONS_KEY}\.mkv\UserChoice", "ProgId", "Other.Player")
    reg.set_value(r"Software\Classes\.mkv", "", fa.PROGID)
    # No UserChoice: fall back to HKCU\Software\Classes\.avi default.
    reg.set_value(r"Software\Classes\.avi", "", fa.PROGID)

    assert fa.current_default_progid(".MP4", registry=reg) == fa.PROGID
    assert fa.current_default_progid("mkv", registry=reg) == "Other.Player"
    assert fa.is_default_for(".mp4", registry=reg) is True
    assert fa.is_default_for(".mkv", registry=reg) is False
    assert fa.default_status([".mp4", ".mkv", ".avi", ".webm"], registry=reg) == {
        ".mp4": True,
        ".mkv": False,
        ".avi": True,
        ".webm": False,
    }


def test_default_status_without_windows_or_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert fa.default_status([".mp4", ".mkv"]) == {".mp4": False, ".mkv": False}
    assert fa.current_default_progid(".mp4") == ""


def test_default_apps_settings_url_versions() -> None:
    assert fa.default_apps_settings_url(19045) == "ms-settings:defaultapps"
    assert fa.default_apps_settings_url(22000) == (
        "ms-settings:defaultapps?registeredAppUser=Local%20Language%20Reactor"
    )
    assert fa.default_apps_settings_url(22621) == (
        "ms-settings:defaultapps?registeredAppUser=Local%20Language%20Reactor"
    )
    assert fa.default_apps_settings_url(26300) == (
        "ms-settings:defaultapps?registeredAppUser=Local%20Language%20Reactor"
    )


def test_cli_help_prints_usage(capsys: pytest.CaptureFixture[str]) -> None:
    assert fa.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "file_association" in out
    assert "--open-settings" in out
    assert "--unregister" in out

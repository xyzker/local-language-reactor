"""Application configuration, font presets, settings, cache, and vocabulary storage."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

APP_NAME = "Local Language Reactor"
APP_ID = "LocalLanguageReactor.Player.1"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
BIN_DIR = PROJECT_ROOT / "bin"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
APP_ICON_PATH = ASSETS_DIR / "app_icon.ico"

# Video formats the player understands (also used for file-association registration
# and the Open dialog filter). Keep lowercase with leading dots.
VIDEO_EXTENSIONS = (
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".flv",
    ".wmv",
    ".m4v",
    ".ts",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".vob",
    ".rmvb",
    ".rm",
    ".ogv",
    ".ogm",
    ".3gp",
    ".3g2",
    ".asf",
    ".divx",
    ".f4v",
    ".wtv",
)

# Audio formats supported by libmpv for music mode (with lyrics rendered as subtitles).
AUDIO_EXTENSIONS = (
    ".mp3",
    ".flac",
    ".wav",
    ".m4a",
    ".m4b",
    ".aac",
    ".ogg",
    ".oga",
    ".opus",
    ".wma",
    ".ape",
    ".aiff",
    ".aif",
    ".mka",
    ".wv",
)

MEDIA_EXTENSIONS = VIDEO_EXTENSIONS + AUDIO_EXTENSIONS


def is_audio_path(path: str | Path) -> bool:
    """Return True when ``path`` has a supported audio-only extension."""
    return Path(path).suffix.lower() in AUDIO_EXTENSIONS


def is_media_path(path: str | Path) -> bool:
    """Return True when ``path`` is a supported video or audio file."""
    ext = Path(path).suffix.lower()
    return ext in VIDEO_EXTENSIONS or ext in AUDIO_EXTENSIONS


def get_app_data_dir() -> Path:
    """Return persistent user data directory under %APPDATA% (or fallback)."""
    base = os.environ.get("APPDATA") or str(Path.home())
    data_dir = Path(base) / "LocalLanguageReactor"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


FONT_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "default",
        "label": "默认现代无衬线 (Segoe UI / 微软雅黑)",
        "family": "Segoe UI",
    },
    {
        "id": "arial",
        "label": "Arial / Helvetica",
        "family": "Arial",
    },
    {
        "id": "verdana",
        "label": "Verdana (宽字距易读)",
        "family": "Verdana",
    },
    {
        "id": "trebuchet",
        "label": "Trebuchet MS",
        "family": "Trebuchet MS",
    },
    {
        "id": "georgia",
        "label": "Georgia (衬线)",
        "family": "Georgia",
    },
    {
        "id": "times",
        "label": "Times New Roman (经典衬线)",
        "family": "Times New Roman",
    },
    {
        "id": "consolas",
        "label": "Consolas (等宽字体)",
        "family": "Consolas",
    },
    {
        "id": "yugothic",
        "label": "Yu Gothic UI (日文・游ゴシック)",
        "family": "Yu Gothic UI",
    },
    {
        "id": "meiryo",
        "label": "Meiryo (日文・メイリオ)",
        "family": "Meiryo",
    },
)


def get_font_family(font_id: str) -> str:
    """Resolve preset ID to Qt font family name."""
    for preset in FONT_PRESETS:
        if preset["id"] == font_id:
            return preset["family"]
    return FONT_PRESETS[0]["family"]


@dataclass
class AppSettings:
    """User preferences mirroring youtube-language-reactor plus local player/subtitle options."""

    enabled: bool = True
    trigger_mode: str = "hover"  # "hover" | "click"
    auto_pronounce_on_hover: bool = True
    auto_pause_on_hover: bool = True
    accent: str = "us"  # "us" | "uk"
    speech_rate: float = 1.0
    audio_engine: str = "auto"  # "auto" | "tts"
    show_line_translation: bool = False
    # 整句中文翻译源："auto" = 微软 → 谷歌 → MyMemory 逐级降级
    translation_provider: str = "auto"
    # 学习语言（原文字幕）："auto" 自动检测 | "en" 英语 | "ja" 日语
    learning_language: str = "auto"
    # 本地 Whisper 字幕生成默认值（faster-whisper）
    whisper_language: str = "auto"  # "auto" | "en" | "ja"
    whisper_model: str = "small"
    whisper_device: str = "auto"  # "auto" | "cuda" | "cpu"
    # 初版字幕生成后的 AI 优化（当前支持 OpenCode Go，默认 deepseek-v4.1-flash）
    ai_optimize_enabled: bool = True
    ai_optimize_provider: str = "opencode_go"
    ai_optimize_api_key: str = ""
    ai_optimize_model: str = "deepseek-v4.1-flash"
    show_sidebar: bool = True
    auto_scroll_sidebar: bool = True
    font_family: str = "default"
    font_size: int = 24
    subtitle_position: list[float] | None = None  # [x_ratio, y_ratio] in 0..1 or None
    keyboard_shortcuts: bool = True
    volume: int = 85
    brightness: int = 0  # mpv video equalizer, -100..100 (0 = neutral)
    playback_speed: float = 1.0
    opensubtitles_api_key: str = ""
    assrt_token: str = ""
    subdl_api_key: str = ""
    # 字幕中心“搜索与下载”上次选择的语种过滤（all / en / ja / zh / bilingual）
    subtitle_search_language: str = "all"
    last_open_dir: str = ""
    recent_files: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> AppSettings:
        defaults = cls()
        if not isinstance(raw, dict):
            return defaults
        kwargs: dict[str, Any] = {}
        for f_name, f_val in asdict(defaults).items():
            if f_name not in raw:
                kwargs[f_name] = f_val
                continue
            val = raw[f_name]
            if f_name == "subtitle_position":
                kwargs[f_name] = normalize_subtitle_position(val)
            elif f_name == "learning_language":
                lang = str(val or "auto").strip().lower()
                kwargs[f_name] = lang if lang in ("auto", "en", "ja") else "auto"
            elif f_name == "whisper_language":
                lang = str(val or "auto").strip().lower()
                kwargs[f_name] = lang if lang in ("auto", "en", "ja") else "auto"
            elif f_name == "whisper_device":
                dev = str(val or "auto").strip().lower()
                kwargs[f_name] = dev if dev in ("auto", "cuda", "cpu") else "auto"
            elif f_name == "subtitle_search_language":
                lang = str(val or "all").strip().lower()
                kwargs[f_name] = (
                    lang if lang in ("all", "en", "ja", "zh", "bilingual") else "all"
                )
            elif f_name == "ai_optimize_enabled":
                kwargs[f_name] = bool(val)
            elif f_name == "ai_optimize_provider":
                provider = str(val or "opencode_go").strip().lower()
                kwargs[f_name] = provider if provider == "opencode_go" else "opencode_go"
            elif f_name == "ai_optimize_api_key":
                kwargs[f_name] = str(val or "").strip()
            elif f_name == "ai_optimize_model":
                model = str(val or "").strip()
                kwargs[f_name] = model or "deepseek-v4.1-flash"
            elif f_name == "recent_files":
                kwargs[f_name] = [str(p) for p in val if isinstance(p, str)][:12] if isinstance(val, list) else []
            else:
                kwargs[f_name] = val
        return cls(**kwargs)


def normalize_subtitle_position(pos: Any) -> list[float] | None:
    """Clamp custom subtitle normalized coordinates to [0, 1]."""
    if not isinstance(pos, (list, tuple)) or len(pos) != 2:
        return None
    try:
        x = float(pos[0])
        y = float(pos[1])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= x <= 1.0) and not (-1e6 < x < 1e6):
        return None
    return [
        round(min(1.0, max(0.0, x)), 4),
        round(min(1.0, max(0.0, y)), 4),
    ]


def normalize_video_key(path: str | Path) -> str:
    """Return a canonical lookup key for a video path (case-normalized on Windows)."""
    try:
        resolved = str(Path(path).resolve())
    except Exception:
        resolved = str(path)
    return os.path.normcase(resolved)


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


@dataclass
class VideoPlaybackState:
    """Persisted playback progress and active subtitle selection for a single video."""

    video_path: str
    position_ms: int = 0
    duration_ms: int = 0
    subtitle_track_id: str = ""
    subtitle_file_path: str = ""
    subtitle_source: str = ""
    audio_track_id: str = ""
    updated_at: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None, fallback_path: str = "") -> VideoPlaybackState | None:
        if not isinstance(raw, dict):
            return None
        video_path = str(raw.get("video_path") or fallback_path or "").strip()
        if not video_path:
            return None
        return cls(
            video_path=video_path,
            position_ms=max(0, _safe_int(raw.get("position_ms"), 0)),
            duration_ms=max(0, _safe_int(raw.get("duration_ms"), 0)),
            subtitle_track_id=str(raw.get("subtitle_track_id") or ""),
            subtitle_file_path=str(raw.get("subtitle_file_path") or ""),
            subtitle_source=str(raw.get("subtitle_source") or ""),
            audio_track_id=str(raw.get("audio_track_id") or ""),
            updated_at=max(0.0, _safe_float(raw.get("updated_at"), 0.0)),
        )


class LocalStore:
    """JSON persistence for settings, vocabulary book, dictionary cache, and playback history."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or get_app_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = self.data_dir / "settings.json"
        self.vocab_path = self.data_dir / "vocab.json"
        self.dict_cache_path = self.data_dir / "dict_cache.json"
        self.history_path = self.data_dir / "playback_history.json"
        self.sub_download_dir = self.data_dir / "subtitles"
        self.sub_download_dir.mkdir(parents=True, exist_ok=True)

    def load_settings(self) -> AppSettings:
        data = self._read_json(self.settings_path, {})
        return AppSettings.from_dict(data if isinstance(data, dict) else {})

    def save_settings(self, settings: AppSettings) -> None:
        self._write_json(self.settings_path, asdict(settings))

    def load_vocab(self) -> list[dict[str, Any]]:
        data = self._read_json(self.vocab_path, [])
        return data if isinstance(data, list) else []

    def save_vocab(self, items: list[dict[str, Any]]) -> None:
        self._write_json(self.vocab_path, items[:3000])

    def load_dict_cache(self) -> dict[str, Any]:
        data = self._read_json(self.dict_cache_path, {})
        return data if isinstance(data, dict) else {}

    def save_dict_cache(self, cache: dict[str, Any], max_entries: int = 2000) -> None:
        if len(cache) > max_entries:
            keys = sorted(cache.keys(), key=lambda k: cache[k].get("cachedAt", 0))
            for k in keys[: len(cache) - max_entries]:
                cache.pop(k, None)
        self._write_json(self.dict_cache_path, cache)

    def load_playback_history(self) -> dict[str, VideoPlaybackState]:
        data = self._read_json(self.history_path, {})
        if not isinstance(data, dict):
            return {}
        out: dict[str, VideoPlaybackState] = {}
        for key, raw in data.items():
            if not isinstance(key, str):
                continue
            state = VideoPlaybackState.from_dict(raw if isinstance(raw, dict) else None, fallback_path=key)
            if state is not None:
                out[normalize_video_key(state.video_path)] = state
        return out

    def save_playback_history(self, history: dict[str, VideoPlaybackState], max_entries: int = 500) -> None:
        items = dict(history)
        if len(items) > max_entries:
            keys = sorted(items.keys(), key=lambda k: items[k].updated_at)
            for k in keys[: len(items) - max_entries]:
                items.pop(k, None)
        payload = {k: asdict(v) for k, v in items.items()}
        self._write_json(self.history_path, payload)

    def get_video_state(self, video_path: str | Path) -> VideoPlaybackState | None:
        key = normalize_video_key(video_path)
        return self.load_playback_history().get(key)

    def upsert_video_state(self, state: VideoPlaybackState, max_entries: int = 500) -> None:
        history = self.load_playback_history()
        key = normalize_video_key(state.video_path)
        history[key] = state
        self.save_playback_history(history, max_entries=max_entries)

    @staticmethod
    def _read_json(path: Path, default: Any) -> Any:
        try:
            if not path.exists():
                return default
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(path)

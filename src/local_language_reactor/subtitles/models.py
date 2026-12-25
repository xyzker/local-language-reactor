"""Data models for subtitle cues, tracks, and search results."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class SubtitleCue:
    """A single timed subtitle line."""

    start_ms: int
    end_ms: int
    text: str
    secondary_text: str = ""  # Optional bilingual line included in dual-language SRT/ASS


@dataclass(slots=True)
class SubtitleTrack:
    """Represents a subtitle source (external file, embedded track, or downloaded)."""

    track_id: str
    title: str
    language: str = "en"
    source: str = "external"  # "external" | "embedded" | "downloaded" | "generated"
    file_path: str = ""
    mpv_sid: int | None = None
    cues: list[SubtitleCue] = field(default_factory=list)


@dataclass(slots=True)
class SubtitleSearchResult:
    """Normalized metadata for a downloadable subtitle candidate."""

    provider: str
    title: str
    language: str
    fmt: str = "srt"
    download_url: str = ""
    detail_id: str = ""
    rating: str = ""
    downloads: int = 0
    release: str = ""
    extra: dict[str, str] = field(default_factory=dict)

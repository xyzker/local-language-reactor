"""Playback cue lookup, A/S/D sentence navigation, and same-folder playlist helpers."""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from pathlib import Path

from local_language_reactor.config import is_audio_path, is_media_path
from local_language_reactor.subtitles.models import SubtitleCue


def _natural_sort_key(path: Path) -> tuple[tuple[int, int | str], ...]:
    """Sort ``episode2`` before ``episode10`` while remaining case-insensitive."""
    parts = re.split(r"(\d+)", path.name.casefold())
    return tuple((1, int(part)) if part.isdigit() else (0, part) for part in parts)


def list_folder_playlist(path: str | Path) -> list[Path]:
    """Return playable siblings of ``path`` in its folder, same media kind, natural-sorted."""
    current = Path(path)
    try:
        current = current.resolve()
        entries = list(current.parent.iterdir())
    except OSError:
        return []

    current_is_audio = is_audio_path(current)
    playlist: list[Path] = []
    for entry in entries:
        try:
            if not entry.is_file() or not is_media_path(entry):
                continue
            resolved = entry.resolve()
        except OSError:
            continue
        # Keep video folders from jumping into unrelated music files (and vice versa).
        if is_audio_path(resolved) != current_is_audio:
            continue
        playlist.append(resolved)
    playlist.sort(key=_natural_sort_key)
    return playlist


def _step_media_file(path: str | Path, step: int) -> Path | None:
    """Return the sibling media file ``step`` positions away, wrapping around the folder."""
    current = Path(path)
    try:
        current = current.resolve()
    except OSError:
        pass
    playlist = list_folder_playlist(current)
    if not playlist:
        return None
    current_key = os.path.normcase(str(current))
    for idx, entry in enumerate(playlist):
        if os.path.normcase(str(entry)) == current_key:
            return playlist[(idx + step) % len(playlist)]
    # The current file disappeared or is not a supported media file:
    # forward starts from the first, backward from the last.
    return playlist[0] if step >= 0 else playlist[-1]


def find_next_media_file(path: str | Path) -> Path | None:
    """Return the next media file in the same folder, wrapping from last back to first."""
    return _step_media_file(path, 1)


def find_previous_media_file(path: str | Path) -> Path | None:
    """Return the previous media file in the same folder, wrapping from first back to last."""
    return _step_media_file(path, -1)


def find_cue_index_at(cues: list[SubtitleCue], start_times: list[int], time_ms: int) -> int:
    """Binary-search active cue index at `time_ms`, or return -1 if between cues."""
    if not cues:
        return -1
    idx = bisect_right(start_times, time_ms) - 1
    if idx >= 0 and time_ms <= cues[idx].end_ms:
        return idx
    return -1


def find_navigation_target(cues: list[SubtitleCue], start_times: list[int], time_ms: int, action: str) -> int:
    """Resolve target cue index for `a` (previous), `s` (repeat current), or `d` (next).

    Matches youtube-language-reactor behavior while handling gaps between cues gracefully.
    """
    if not cues:
        return -1

    active_idx = find_cue_index_at(cues, start_times, time_ms)
    if active_idx >= 0:
        idx = active_idx
        if action == "a":
            return max(0, idx - 1)
        if action == "d":
            return min(len(cues) - 1, idx + 1)
        return idx

    # Between cues: bisect_right gives the next upcoming cue index
    next_idx = bisect_right(start_times, time_ms)
    if action == "a":
        # Jump to the cue that just finished (or previous one)
        return max(0, next_idx - 1)
    if action == "d":
        return min(len(cues) - 1, next_idx)
    # Repeat 's' while in a gap -> repeat the most recent cue (or first cue)
    return max(0, next_idx - 1)

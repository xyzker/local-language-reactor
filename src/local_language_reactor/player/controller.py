"""Playback cue lookup, A/S/D sentence navigation, and hover auto-pause state helpers."""

from __future__ import annotations

from bisect import bisect_right

from local_language_reactor.subtitles.models import SubtitleCue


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

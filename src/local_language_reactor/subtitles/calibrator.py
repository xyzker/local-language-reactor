"""Subtitle timing calibration utilities: global shift, 1-point anchor, 2-point linear/FPS fit."""

from __future__ import annotations

from copy import deepcopy

from local_language_reactor.subtitles.models import SubtitleCue

FPS_PRESETS: tuple[tuple[str, float], ...] = (
    ("23.976 → 25.000 fps (电影转PAL加速)", 23.976 / 25.0),
    ("25.000 → 23.976 fps (PAL转电影减速)", 25.0 / 23.976),
    ("23.976 → 24.000 fps", 23.976 / 24.0),
    ("24.000 → 23.976 fps", 24.0 / 23.976),
    ("24.000 → 25.000 fps", 24.0 / 25.0),
    ("25.000 → 24.000 fps", 25.0 / 24.0),
)


def apply_linear_transform(
    cues: list[SubtitleCue],
    offset_ms: int = 0,
    scale: float = 1.0,
    min_duration_ms: int = 150,
) -> list[SubtitleCue]:
    """Apply affine timing transform `t_new = round(t * scale + offset_ms)` safely."""
    if not cues:
        return []
    if scale <= 0:
        raise ValueError("Scale factor must be positive")

    transformed: list[SubtitleCue] = []
    for cue in cues:
        new_start = max(0, round(cue.start_ms * scale + offset_ms))
        raw_end = round(cue.end_ms * scale + offset_ms)
        new_end = max(new_start + min_duration_ms, raw_end)
        transformed.append(
            SubtitleCue(
                start_ms=new_start,
                end_ms=new_end,
                text=cue.text,
                secondary_text=cue.secondary_text,
            )
        )

    transformed.sort(key=lambda c: (c.start_ms, c.end_ms))
    return transformed


def shift_cues(cues: list[SubtitleCue], delta_ms: int) -> list[SubtitleCue]:
    """Shift all subtitle cues by a constant millisecond offset."""
    return apply_linear_transform(cues, offset_ms=delta_ms, scale=1.0)


def align_cue_to_time(cues: list[SubtitleCue], cue_index: int, target_video_ms: int) -> tuple[list[SubtitleCue], int]:
    """Shift all cues so `cues[cue_index].start_ms` aligns to `target_video_ms`.

    Returns `(new_cues, applied_delta_ms)`.
    """
    if not (0 <= cue_index < len(cues)):
        raise IndexError(f"Invalid cue index: {cue_index}")
    delta_ms = int(target_video_ms) - cues[cue_index].start_ms
    return shift_cues(cues, delta_ms), delta_ms


def two_point_calibrate(
    cues: list[SubtitleCue],
    idx1: int,
    target_ms_1: int,
    idx2: int,
    target_ms_2: int,
) -> tuple[list[SubtitleCue], float, int]:
    """Fit a linear drift correction `(scale, offset_ms)` from two subtitle-to-video anchors."""
    if not (0 <= idx1 < len(cues)) or not (0 <= idx2 < len(cues)):
        raise IndexError("Anchor cue index out of range")
    if idx1 == idx2:
        raise ValueError("Two distinct cues are required for two-point calibration")

    sub1 = cues[idx1].start_ms
    sub2 = cues[idx2].start_ms
    if sub1 == sub2:
        raise ValueError("Anchor cues must have different subtitle timestamps")
    if target_ms_1 == target_ms_2:
        raise ValueError("Target video timestamps must be different")

    scale = (target_ms_2 - target_ms_1) / (sub2 - sub1)
    if scale <= 0.1 or scale >= 10.0:
        raise ValueError(f"Unrealistic time stretch scale calculated ({scale:.4f}); check anchor points")

    offset_ms = round(target_ms_1 - scale * sub1)
    return apply_linear_transform(cues, offset_ms=offset_ms, scale=scale), scale, offset_ms


def clone_cues(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Return a deep copy of cues for non-destructive undo/reset."""
    return deepcopy(cues)


def format_ms(ms: int) -> str:
    """Format milliseconds as HH:MM:SS.mmm (or MM:SS.mmm if < 1 hour)."""
    sign = "-" if ms < 0 else ""
    total = abs(int(ms))
    hours, rem = divmod(total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    if hours > 0:
        return f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{sign}{minutes:02d}:{seconds:02d}.{millis:03d}"

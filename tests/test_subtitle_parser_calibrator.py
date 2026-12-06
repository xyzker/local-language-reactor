"""Tests for subtitle parsing, bilingual splitting, calibration, and A/S/D cue navigation."""

from local_language_reactor.player.controller import find_cue_index_at, find_navigation_target
from local_language_reactor.subtitles.calibrator import (
    align_cue_to_time,
    apply_linear_transform,
    shift_cues,
    two_point_calibrate,
)
from local_language_reactor.subtitles.models import SubtitleCue
from local_language_reactor.subtitles.parser import (
    discover_local_subtitles,
    load_subtitle_file,
    parse_subtitle_text,
    save_subtitle_file,
)


def test_parse_bilingual_srt_and_gbk_roundtrip(tmp_path):
    srt_text = (
        "1\n"
        "00:00:01,000 --> 00:00:03,500\n"
        "<i>Hello world!</i>\n"
        "你好，世界！\n\n"
        "2\n"
        "00:00:05,000 --> 00:00:08,000\n"
        "Let's learn English.\n"
        "让我们一起学英语。\n"
    )
    sub_path = tmp_path / "movie.en.srt"
    sub_path.write_bytes(srt_text.encode("gb18030"))

    cues = load_subtitle_file(sub_path)
    assert len(cues) == 2
    assert cues[0].text == "Hello world!"
    assert cues[0].secondary_text == "你好，世界！"
    assert cues[0].start_ms == 1000
    assert cues[0].end_ms == 3500

    out_path = tmp_path / "exported.srt"
    save_subtitle_file(cues, out_path)
    reloaded = load_subtitle_file(out_path)
    assert len(reloaded) == 2
    assert reloaded[1].text == "Let's learn English."
    assert reloaded[1].secondary_text == "让我们一起学英语。"


def test_ass_dual_line_dedup_and_discovery(tmp_path):
    ass_content = """[Script Info]
ScriptType: v4.00+

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,2,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:02.00,0:00:04.50,Default,,0,0,0,,{\\an8}First line
Dialogue: 0,0:00:02.00,0:00:04.50,Default,,0,0,0,,第一行
"""
    cues = parse_subtitle_text(ass_content, fmt="ass")
    assert len(cues) == 1
    assert cues[0].text == "First line"
    assert cues[0].secondary_text == "第一行"

    video = tmp_path / "DemoMovie.mkv"
    video.write_bytes(b"\x00")
    sub = tmp_path / "DemoMovie.eng.srt"
    sub.write_text("1\n00:00:01,000 --> 00:00:02,000\nTest line\n", encoding="utf-8")
    tracks = discover_local_subtitles(video)
    assert len(tracks) == 1
    assert tracks[0].language == "en"


def test_calibration_shift_anchor_and_two_point():
    cues = [
        SubtitleCue(start_ms=1000, end_ms=2500, text="Line 1"),
        SubtitleCue(start_ms=10000, end_ms=12000, text="Line 2"),
        SubtitleCue(start_ms=61000, end_ms=63000, text="Line 3"),
    ]
    shifted = shift_cues(cues, -1500)
    assert shifted[0].start_ms == 0
    assert shifted[0].end_ms == 1000
    assert shifted[1].start_ms == 8500

    aligned, delta = align_cue_to_time(cues, 1, 12500)
    assert delta == 2500
    assert aligned[0].start_ms == 3500
    assert aligned[1].start_ms == 12500

    # Simulate 2x speed drift + 500ms offset
    stretched, scale, offset = two_point_calibrate(cues, 0, 2500, 2, 122500)
    assert abs(scale - 2.0) < 1e-6
    assert offset == 500
    assert stretched[1].start_ms == 20500

    fps_scaled = apply_linear_transform(cues, offset_ms=0, scale=23.976 / 25.0)
    assert fps_scaled[2].start_ms < cues[2].start_ms


def test_asd_cue_navigation():
    cues = [
        SubtitleCue(start_ms=2000, end_ms=4000, text="Cue 0"),
        SubtitleCue(start_ms=6000, end_ms=8000, text="Cue 1"),
        SubtitleCue(start_ms=10000, end_ms=12000, text="Cue 2"),
    ]
    starts = [c.start_ms for c in cues]

    assert find_cue_index_at(cues, starts, 3000) == 0
    assert find_cue_index_at(cues, starts, 5000) == -1

    # Inside Cue 1
    assert find_navigation_target(cues, starts, 6500, "a") == 0
    assert find_navigation_target(cues, starts, 6500, "s") == 1
    assert find_navigation_target(cues, starts, 6500, "d") == 2

    # In gap between Cue 0 and Cue 1
    assert find_navigation_target(cues, starts, 5000, "a") == 0
    assert find_navigation_target(cues, starts, 5000, "s") == 0
    assert find_navigation_target(cues, starts, 5000, "d") == 1


def test_bilingual_cue_ratio_helpers():
    from local_language_reactor.subtitles.parser import bilingual_cue_ratio, cue_is_bilingual

    bilingual = parse_subtitle_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHello there\n你好\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\nHow are you?\n你好吗？\n"
    )
    assert bilingual_cue_ratio(bilingual) == 1.0
    assert all(cue_is_bilingual(c) for c in bilingual)

    chinese_only = parse_subtitle_text("1\n00:00:01,000 --> 00:00:02,000\n你好\n")
    assert bilingual_cue_ratio(chinese_only) == 0.0
    assert not cue_is_bilingual(chinese_only[0])

    mixed = parse_subtitle_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHello there\n你好\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\nNo translation here\n"
    )
    assert cue_is_bilingual(mixed[0])
    assert not cue_is_bilingual(mixed[1])
    assert bilingual_cue_ratio(mixed) == 0.5
    assert bilingual_cue_ratio([]) == 0.0

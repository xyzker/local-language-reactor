"""Embedded subtitle track inspection and fast extraction from MKV (pure-Python EBML) and ffmpeg."""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path
from typing import BinaryIO

from local_language_reactor.subtitles.models import SubtitleCue, SubtitleTrack
from local_language_reactor.subtitles.parser import (
    clean_subtitle_line,
    decode_subtitle_bytes,
    parse_subtitle_text,
    split_bilingual_lines,
)

# Matroska EBML Element IDs
ID_EBML = 0x1A45DFA3
ID_SEGMENT = 0x18538067
ID_INFO = 0x1549A966
ID_TIMESTAMP_SCALE = 0x2AD7B1
ID_TRACKS = 0x1654AE6B
ID_TRACK_ENTRY = 0xAE
ID_TRACK_NUMBER = 0xD7
ID_TRACK_TYPE = 0x83
ID_CODEC_ID = 0x86
ID_LANGUAGE = 0x22B59C
ID_LANGUAGE_BCP47 = 0x22B59D
ID_NAME = 0x536E
ID_CLUSTER = 0x1F43B675
ID_CLUSTER_TIMESTAMP = 0xE7
ID_SIMPLE_BLOCK = 0xA3
ID_BLOCK_GROUP = 0xA0
ID_BLOCK = 0xA1
ID_BLOCK_DURATION = 0x9B

TEXT_CODECS = {"S_TEXT/UTF8", "S_TEXT/ASCII", "S_TEXT/ASS", "S_TEXT/SSA", "S_TEXT/WEBVTT"}


def _read_vint_id(f: BinaryIO) -> tuple[int, int] | None:
    first = f.read(1)
    if not first:
        return None
    b0 = first[0]
    if b0 == 0:
        return None
    length = 1
    mask = 0x80
    while (b0 & mask) == 0:
        mask >>= 1
        length += 1
        if length > 4:
            return None
    val = b0
    rest = f.read(length - 1)
    if len(rest) != length - 1:
        return None
    for b in rest:
        val = (val << 8) | b
    return val, length


def _read_vint_size(f: BinaryIO) -> tuple[int, int] | None:
    first = f.read(1)
    if not first:
        return None
    b0 = first[0]
    if b0 == 0:
        return None
    length = 1
    mask = 0x80
    while (b0 & mask) == 0:
        mask >>= 1
        length += 1
        if length > 8:
            return None
    val = b0 & (mask - 1)
    rest = f.read(length - 1)
    if len(rest) != length - 1:
        return None
    all_ones = (1 << (7 * length)) - 1
    for b in rest:
        val = (val << 8) | b
    if val == all_ones:
        return -1, length  # Unknown / streaming size
    return val, length


def _read_uint(f: BinaryIO, size: int) -> int:
    if size <= 0:
        return 0
    raw = f.read(size)
    return int.from_bytes(raw, "big", signed=False)


def _read_str(f: BinaryIO, size: int) -> str:
    if size <= 0:
        return ""
    return f.read(size).rstrip(b"\x00").decode("utf-8", errors="replace")


def _parse_mkv_track_entry(f: BinaryIO, end_pos: int) -> dict | None:
    info: dict = {"track_number": None, "track_type": None, "codec_id": "", "language": "", "name": ""}
    while f.tell() < end_pos:
        id_res = _read_vint_id(f)
        sz_res = _read_vint_size(f)
        if not id_res or not sz_res:
            break
        eid, _ = id_res
        size, _ = sz_res
        next_pos = f.tell() + max(0, size)
        if eid == ID_TRACK_NUMBER:
            info["track_number"] = _read_uint(f, size)
        elif eid == ID_TRACK_TYPE:
            info["track_type"] = _read_uint(f, size)
        elif eid == ID_CODEC_ID:
            info["codec_id"] = _read_str(f, size)
        elif eid == ID_LANGUAGE:
            if not info["language"]:
                info["language"] = _read_str(f, size)
        elif eid == ID_LANGUAGE_BCP47:
            info["language"] = _read_str(f, size)
        elif eid == ID_NAME:
            info["name"] = _read_str(f, size)
        f.seek(next_pos)
    if info["track_type"] == 0x11 and info["track_number"] is not None:
        return info
    return None


def _parse_block_header(f: BinaryIO, payload_end: int) -> tuple[int, int, bytes] | None:
    start = f.tell()
    if start >= payload_end:
        return None
    sz_res = _read_vint_size(f)
    if not sz_res:
        return None
    track_num, _ = sz_res
    hdr = f.read(3)
    if len(hdr) < 3:
        return None
    rel_ts, flags = struct.unpack(">hB", hdr)
    lacing = (flags & 0x06) >> 1
    if lacing != 0:
        # Rare for text subtitle blocks; read remaining payload directly as fallback
        pass
    data_len = max(0, payload_end - f.tell())
    payload = f.read(data_len)
    return track_num, rel_ts, payload


def _decode_mkv_sub_payload(codec_id: str, payload: bytes) -> str:
    raw = decode_subtitle_bytes(payload)
    if codec_id in {"S_TEXT/ASS", "S_TEXT/SSA"}:
        # Matroska stores ASS dialogue as: ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text
        parts = raw.split(",", 8)
        if len(parts) == 9:
            raw = parts[8]
    return clean_subtitle_line(raw)


def extract_mkv_text_subtitles(video_path: str | Path) -> list[SubtitleTrack]:
    """Extract all text subtitle tracks directly from an MKV/WebM file without external tools."""
    vp = Path(video_path)
    if not vp.exists() or vp.suffix.lower() not in {".mkv", ".webm", ".mka", ".mks"}:
        return []

    file_size = vp.stat().st_size
    tracks_meta: dict[int, dict] = {}
    cues_by_track: dict[int, list[SubtitleCue]] = {}
    timestamp_scale = 1_000_000  # ns per tick -> default 1ms

    with vp.open("rb") as f:
        while f.tell() < file_size:
            id_res = _read_vint_id(f)
            sz_res = _read_vint_size(f)
            if not id_res or not sz_res:
                break
            eid, _ = id_res
            size, _ = sz_res
            elem_end = file_size if size < 0 else min(file_size, f.tell() + size)

            if eid == ID_SEGMENT:
                while f.tell() < elem_end:
                    s_id_res = _read_vint_id(f)
                    s_sz_res = _read_vint_size(f)
                    if not s_id_res or not s_sz_res:
                        break
                    seid, _ = s_id_res
                    ssize, _ = s_sz_res
                    selem_end = elem_end if ssize < 0 else min(elem_end, f.tell() + ssize)

                    if seid == ID_INFO:
                        while f.tell() < selem_end:
                            i_id = _read_vint_id(f)
                            i_sz = _read_vint_size(f)
                            if not i_id or not i_sz:
                                break
                            ieid, _ = i_id
                            isize, _ = i_sz
                            iend = min(selem_end, f.tell() + max(0, isize))
                            if ieid == ID_TIMESTAMP_SCALE:
                                val = _read_uint(f, isize)
                                if val > 0:
                                    timestamp_scale = val
                            f.seek(iend)

                    elif seid == ID_TRACKS:
                        while f.tell() < selem_end:
                            t_id = _read_vint_id(f)
                            t_sz = _read_vint_size(f)
                            if not t_id or not t_sz:
                                break
                            teid, _ = t_id
                            tsize, _ = t_sz
                            tend = min(selem_end, f.tell() + max(0, tsize))
                            if teid == ID_TRACK_ENTRY:
                                meta = _parse_mkv_track_entry(f, tend)
                                if meta and meta["codec_id"] in TEXT_CODECS:
                                    tnum = int(meta["track_number"])
                                    tracks_meta[tnum] = meta
                                    cues_by_track[tnum] = []
                            f.seek(tend)

                    elif seid == ID_CLUSTER:
                        if not tracks_meta:
                            # No text subtitle tracks found in Tracks header; skip scanning clusters
                            break
                        cluster_ts = 0
                        while f.tell() < selem_end:
                            c_id = _read_vint_id(f)
                            c_sz = _read_vint_size(f)
                            if not c_id or not c_sz:
                                break
                            ceid, _ = c_id
                            csize, _ = c_sz
                            cend = selem_end if csize < 0 else min(selem_end, f.tell() + csize)

                            if ceid == ID_CLUSTER_TIMESTAMP:
                                cluster_ts = _read_uint(f, csize)
                            elif ceid == ID_SIMPLE_BLOCK:
                                # Peek track vint first to skip video/audio packets rapidly
                                b_start = f.tell()
                                sz_peek = _read_vint_size(f)
                                if sz_peek and sz_peek[0] in tracks_meta:
                                    f.seek(b_start)
                                    parsed = _parse_block_header(f, cend)
                                    if parsed:
                                        tnum, rel_ts, payload = parsed
                                        start_ms = max(0, round((cluster_ts + rel_ts) * timestamp_scale / 1_000_000))
                                        cleaned = _decode_mkv_sub_payload(tracks_meta[tnum]["codec_id"], payload)
                                        if cleaned:
                                            en_t, cn_t = split_bilingual_lines(cleaned)
                                            cues_by_track[tnum].append(
                                                SubtitleCue(
                                                    start_ms=start_ms,
                                                    end_ms=start_ms + 3000,
                                                    text=en_t,
                                                    secondary_text=cn_t,
                                                )
                                            )
                            elif ceid == ID_BLOCK_GROUP:
                                blk_tnum = None
                                blk_rel = 0
                                blk_payload = b""
                                blk_dur = None
                                while f.tell() < cend:
                                    bg_id = _read_vint_id(f)
                                    bg_sz = _read_vint_size(f)
                                    if not bg_id or not bg_sz:
                                        break
                                    bgeid, _ = bg_id
                                    bgsize, _ = bg_sz
                                    bgend = min(cend, f.tell() + max(0, bgsize))
                                    if bgeid == ID_BLOCK:
                                        b_start = f.tell()
                                        sz_peek = _read_vint_size(f)
                                        if sz_peek and sz_peek[0] in tracks_meta:
                                            f.seek(b_start)
                                            parsed = _parse_block_header(f, bgend)
                                            if parsed:
                                                blk_tnum, blk_rel, blk_payload = parsed
                                        else:
                                            # Not a subtitle track we care about; skip whole BlockGroup
                                            f.seek(cend)
                                            break
                                    elif bgeid == ID_BLOCK_DURATION and blk_tnum is not None:
                                        blk_dur = _read_uint(f, bgsize)
                                    f.seek(bgend)

                                if blk_tnum is not None and blk_payload:
                                    start_ms = max(0, round((cluster_ts + blk_rel) * timestamp_scale / 1_000_000))
                                    dur_ms = (
                                        max(150, round(blk_dur * timestamp_scale / 1_000_000))
                                        if blk_dur is not None
                                        else 3000
                                    )
                                    cleaned = _decode_mkv_sub_payload(tracks_meta[blk_tnum]["codec_id"], blk_payload)
                                    if cleaned:
                                        en_t, cn_t = split_bilingual_lines(cleaned)
                                        cues_by_track[blk_tnum].append(
                                            SubtitleCue(
                                                start_ms=start_ms,
                                                end_ms=start_ms + dur_ms,
                                                text=en_t,
                                                secondary_text=cn_t,
                                            )
                                        )
                            f.seek(cend)
                    f.seek(selem_end)
                break
            f.seek(elem_end)

    result: list[SubtitleTrack] = []
    for idx, (tnum, meta) in enumerate(tracks_meta.items(), start=1):
        cues = cues_by_track.get(tnum, [])
        if not cues:
            continue
        cues.sort(key=lambda c: (c.start_ms, c.end_ms))
        # Clamp default 3000ms SimpleBlock end_ms against next cue start
        for i in range(len(cues) - 1):
            if cues[i].end_ms > cues[i + 1].start_ms:
                cues[i].end_ms = max(cues[i].start_ms + 150, cues[i + 1].start_ms - 10)
        lang = meta.get("language") or "und"
        name = meta.get("name") or f"Track {idx}"
        result.append(
            SubtitleTrack(
                track_id=f"mkv:{tnum}",
                title=f"内嵌 · {name} ({lang})",
                language=lang,
                source="embedded",
                file_path=str(vp),
                mpv_sid=idx,
                cues=cues,
            )
        )
    return result


def extract_with_ffmpeg(video_path: str | Path, subtitle_stream_index: int = 0) -> list[SubtitleCue]:
    """Optional ffmpeg extraction fallback for MP4 tx3g / mov_text embedded tracks."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return []
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-map",
        f"0:s:{subtitle_stream_index}",
        "-f",
        "srt",
        "pipe:1",
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            timeout=25,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode == 0 and res.stdout:
            return parse_subtitle_text(decode_subtitle_bytes(res.stdout), fmt="srt")
    except Exception:
        pass
    return []

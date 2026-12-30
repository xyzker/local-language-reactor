"""Local speech-to-text subtitle generation for video files using faster-whisper.

Uses the open-source `faster-whisper` project (https://github.com/SYSTRAN/faster-whisper),
which runs Whisper models through CTranslate2 and decodes video/audio with PyAV, so no
external ffmpeg installation is needed.  Both Japanese and English are supported, with
optional automatic language detection.  The model is downloaded from Hugging Face the
first time a given size is used and then runs offline.
"""

from __future__ import annotations

import os
import re
import sys
import sysconfig
import threading
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from local_language_reactor.subtitles.ai_optimizer import (
    AiOptimizationConfig,
    AiSubtitleOptimizationCancelled,
    optimize_subtitles,
)
from local_language_reactor.subtitles.models import SubtitleCue
from local_language_reactor.subtitles.parser import clamp_long_cue_durations, save_subtitle_file

SUPPORTED_LANGUAGES: tuple[str, ...] = ("en", "ja")
LANGUAGE_LABELS: dict[str, str] = {"en": "英语", "ja": "日语", "auto": "自动检测"}
WHISPER_MODEL_CHOICES: tuple[str, ...] = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
)
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_DEVICE = "auto"
# Set once CUDA fails at transcribe time (most commonly missing cuBLAS/cuDNN DLLs).
# Later 'auto'/'cuda' loads then go straight to CPU in the same app session.
_CUDA_RUNTIME_FAILED = False
WHISPER_DEVICE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto", "自动（优先 GPU）"),
    ("cuda", "GPU (CUDA)"),
    ("cpu", "CPU"),
)

ProgressCallback = Callable[[float, str, int], None]
StatusCallback = Callable[[str], None]

_NVIDIA_DLL_HANDLES: list[Any] = []
_NVIDIA_DLL_DIRS: list[str] = []
_NVIDIA_DLL_REGISTERED = False


def register_nvidia_dll_dirs() -> list[str]:
    """Make pip-installed CUDA/cuDNN DLLs discoverable by CTranslate2 on Windows.

    Installing ``nvidia-cublas-cu12`` / ``nvidia-cudnn-cu12`` drops ``cublas64_12.dll``
    and the cuDNN 9 libraries under ``site-packages/nvidia/*/bin`` rather than in the
    system PATH.  CTranslate2 loads them lazily, so adding those folders to both the
    process DLL search path and PATH lets GPU transcription work without a system-wide
    CUDA Toolkit install or administrator rights.  Returns the registered directories.
    """
    global _NVIDIA_DLL_REGISTERED
    if _NVIDIA_DLL_REGISTERED:
        return list(_NVIDIA_DLL_DIRS)
    _NVIDIA_DLL_REGISTERED = True

    candidate_roots: list[Path] = []
    for key in ("purelib", "platlib"):
        base = sysconfig.get_paths().get(key)
        if base:
            candidate_roots.append(Path(base) / "nvidia")
    candidate_roots.append(Path(sys.prefix) / "Lib" / "site-packages" / "nvidia")

    dirs: list[str] = []
    seen: set[str] = set()
    for root in candidate_roots:
        try:
            if not root.is_dir():
                continue
            for sub in sorted(root.iterdir()):
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    resolved = str(bin_dir.resolve())
                    if resolved not in seen:
                        seen.add(resolved)
                        dirs.append(resolved)
        except Exception:
            continue

    if not dirs:
        return []
    if sys.platform == "win32":
        for folder in dirs:
            try:
                _NVIDIA_DLL_HANDLES.append(os.add_dll_directory(folder))
            except Exception:
                pass
        os.environ["PATH"] = os.pathsep.join(dirs) + os.pathsep + os.environ.get("PATH", "")
    _NVIDIA_DLL_DIRS.extend(dirs)
    return list(_NVIDIA_DLL_DIRS)


class SubtitleGenerationError(RuntimeError):
    """Raised when local subtitle generation cannot run or fails."""


class SubtitleGenerationCancelled(SubtitleGenerationError):
    """Raised when the user cancels an in-progress subtitle generation."""


@dataclass(slots=True)
class GenerationResult:
    """Result of transcribing one video into timed subtitle cues."""

    cues: list[SubtitleCue]
    language: str
    duration_ms: int = 0
    model: str = DEFAULT_WHISPER_MODEL
    device: str = DEFAULT_WHISPER_DEVICE
    output_path: Path | None = None
    # Result of the optional LLM optimization pass after the initial Whisper pass.
    ai_optimized: bool = False
    ai_changed_count: int = 0
    ai_rechecked_count: int = 0
    ai_error: str = ""
    # Kept so the post-LLM re-recognition pass can reuse the loaded Whisper model.
    _whisper_model: Any | None = field(default=None, repr=False, compare=False)


def is_faster_whisper_available() -> bool:
    """Return True when the optional faster-whisper package can be imported."""
    register_nvidia_dll_dirs()
    try:
        import faster_whisper  # noqa: F401  # type: ignore[import-not-found]
    except Exception:
        return False
    return True


def normalize_generation_language(lang: str | None) -> str:
    """Normalize a language option to 'auto', 'ja', or 'en'."""
    value = str(lang or "auto").strip().lower()
    if value in ("", "auto", "detect", "自动"):
        return "auto"
    if value in ("ja", "jp", "jpn", "japanese", "日本語", "日"):
        return "ja"
    if value in ("en", "eng", "english", "英语"):
        return "en"
    raise SubtitleGenerationError(
        f"不支持的识别语言：{lang!s}。当前仅支持英语 (en)、日语 (ja) 或自动检测 (auto)。"
    )


def language_label(lang: str) -> str:
    return LANGUAGE_LABELS.get(str(lang).lower(), str(lang))


def _segment_value(seg: Any, key: str, default: Any = None) -> Any:
    if isinstance(seg, dict):
        return seg.get(key, default)
    return getattr(seg, key, default)


def _clean_segment_text(raw: Any) -> str:
    text = str(raw or "")
    text = text.replace("\u3000", " ").strip()
    return " ".join(text.split())


# Stock phrases Whisper hallucinates during long instrumental/silent stretches.
# These strings are shared by the post-filter (drop when no_speech_prob is high) and
# the recovery pass (re-transcribe with a shifted window when one appears).
_HALLUCINATION_SNIPPETS: tuple[str, ...] = (
    "ご視聴ありがとうございました",
    "ご視聴頂きありがとうございました",
    "チャンネル登録",
    "高評価",
    "作詞・作曲・編曲",
    "soundhodori",
    "사운드호돌이",
    "instagram&twitter",
    "thanksforwatching",
    "pleasesubscribe",
    "subtitlesby",
    "amara.org",
)
# Short everyday phrases that Whisper also hallucinates over silence/noise (very
# common in adult audio: moaning/breathing gets decoded as "おやすみなさい").
# They are legitimate lines when spoken normally, so only drop them when Whisper
# stretches one across most of a 30s window: a real utterance lasts a couple of
# seconds, while these hallucinations fill the whole window.
_STRETCHED_HALLUCINATION_PHRASES: tuple[str, ...] = (
    "おやすみなさい",
    "おやすみ",
    "お疲れ様でした",
    "おつかれさまでした",
    "おすすめの動画をご覧ください",
    "次の動画でお会いしましょう",
    "チェックしてみる",
    "この動画の字幕は視聴者によって作成されました",
)
_STRETCHED_HALLUCINATION_MIN_SECONDS = 8.0
_RETRY_WINDOW_SECONDS = 30.0
# Shift the 30s Whisper window so a hallucination-prone alignment is not reused.
# The +15s shift reliably recovers singing that a window starting at 275s turned
# into "作詞・作曲・編曲 初音ミク" (real line appears around 290-304s).
_RETRY_SHIFTS: tuple[float, ...] = (15.0, -10.0, 5.0, -15.0, 20.0)
# Consecutive hallucinated windows can span much longer than 30s (e.g. a 90s
# instrumental intro).  Slide extra overlapping windows across the whole span so
# lyrics near its end are re-heard instead of only sampling around its start.
_RETRY_SLIDE_SECONDS = 10.0
_RETRY_SLIDE_MARGIN_SECONDS = 15.0
_MAX_RETRY_WINDOWS_PER_GROUP = 32
_MAX_RETRY_GROUPS = 40


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def _is_hallucination_text(text: str) -> bool:
    compact = _compact_text(text)
    return any(snippet in compact for snippet in _HALLUCINATION_SNIPPETS)


_STRETCHED_HALLUCINATION_TEXTS = frozenset(
    _compact_text(phrase).strip("。、,.!?！？…‥")
    for phrase in _STRETCHED_HALLUCINATION_PHRASES
)


def _is_stretched_hallucination(record: dict[str, Any]) -> bool:
    """True when a short everyday phrase is stretched over a long window."""
    text = _compact_text(_clean_segment_text(record.get("text", ""))).strip(
        "。、,.!?！？…‥"
    )
    if text not in _STRETCHED_HALLUCINATION_TEXTS:
        return False
    try:
        start = float(record.get("start", 0.0) or 0.0)
        end = float(record.get("end", 0.0) or 0.0)
    except (TypeError, ValueError):
        return False
    return end - start >= _STRETCHED_HALLUCINATION_MIN_SECONDS


def _is_silence_hallucination(text: str, no_speech_prob: Any) -> bool:
    if no_speech_prob is None:
        return False
    try:
        prob = float(no_speech_prob)
    except (TypeError, ValueError):
        return False
    return prob > 0.8 and _is_hallucination_text(text)


def _segment_record(seg: Any, offset: float = 0.0) -> dict[str, Any]:
    try:
        start = offset + float(_segment_value(seg, "start", 0.0) or 0.0)
        end = offset + float(_segment_value(seg, "end", 0.0) or 0.0)
    except (TypeError, ValueError):
        start, end = offset, offset
    return {
        "start": start,
        "end": end,
        "text": _clean_segment_text(_segment_value(seg, "text", "")),
        "no_speech_prob": _segment_value(seg, "no_speech_prob", None),
        "avg_logprob": _segment_value(seg, "avg_logprob", None),
        "compression_ratio": _segment_value(seg, "compression_ratio", None),
    }


def _is_suspicious_record(record: dict[str, Any]) -> bool:
    """True for known Whisper stock hallucinations that deserve a retry.

    Only strings from ``_HALLUCINATION_SNIPPETS`` are retried: triggering on every
    long/low-text segment replaced real dialogue with newly hallucinated text when
    overlapping shifts hallucinated the same thing.  Stretched everyday phrases
    (``_STRETCHED_HALLUCINATION_PHRASES``) are dropped directly in
    ``segments_to_cues`` instead: retrying a 30s non-speech window mostly just
    produces more hallucinations and costs another pass over the audio.
    """
    return _is_hallucination_text(_clean_segment_text(record.get("text", "")))


def _suspicious_groups(
    records: list[dict[str, Any]],
    suspect_indices: Iterable[int] | None = None,
) -> list[list[int]]:
    if suspect_indices is not None:
        indices: list[int] = []
        seen: set[int] = set()
        for raw in suspect_indices:
            try:
                idx = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(records) and idx not in seen:
                seen.add(idx)
                indices.append(idx)
        indices.sort()
        groups: list[list[int]] = []
        for idx in indices:
            if groups and groups[-1][-1] == idx - 1:
                prev = records[idx - 1]
                try:
                    gap = float(records[idx].get("start", 0.0)) - float(prev.get("end", 0.0))
                except (TypeError, ValueError):
                    gap = 999.0
                if gap <= 1.5:
                    groups[-1].append(idx)
                    continue
            groups.append([idx])
        return groups
    groups = []
    for idx, record in enumerate(records):
        if not _is_suspicious_record(record):
            continue
        if groups and groups[-1][-1] == idx - 1:
            prev = records[idx - 1]
            try:
                gap = float(record.get("start", 0.0)) - float(prev.get("end", 0.0))
            except (TypeError, ValueError):
                gap = 999.0
            if gap <= 1.5:
                groups[-1].append(idx)
                continue
        groups.append([idx])
    return groups


def _texts_similar(a: str, b: str) -> bool:
    ca, cb = _compact_text(a), _compact_text(b)
    if not ca or not cb:
        return False
    if ca == cb or ca in cb or cb in ca:
        return True
    match = SequenceMatcher(None, ca, cb, autojunk=False).find_longest_match(
        0, len(ca), 0, len(cb)
    )
    return match.size >= max(3, min(len(ca), len(cb)) // 2)


def _decode_audio_for_retry(video_path: str | Path) -> Any | None:
    """Decode audio once for shifted-window retries; None if decoding is unavailable."""
    try:
        from faster_whisper.audio import decode_audio  # type: ignore[import-not-found]

        return decode_audio(str(video_path), sampling_rate=16000)
    except Exception:
        return None


def _retry_window_starts(range_start: float, range_end: float, duration: float) -> list[float]:
    """Return 30s-window starts covering a whole suspicious span.

    The start-aligned shifts are tried first because they recover a single
    hallucinated window well.  When the group spans more than one window, extra
    windows slide across the entire range with overlap, otherwise singing hidden
    near the end of a long hallucinated stretch (such as an instrumental intro)
    is never heard by any retry window.
    """
    max_start = max(0.0, duration - 2.0)
    starts: list[float] = []

    def _add(start: float) -> None:
        clamped = min(max(0.0, start), max_start)
        if min(clamped + _RETRY_WINDOW_SECONDS, duration) - clamped < 2.0:
            return
        if any(abs(clamped - existing) < 1.0 for existing in starts):
            return
        if len(starts) >= _MAX_RETRY_WINDOWS_PER_GROUP:
            return
        starts.append(clamped)

    for shift in _RETRY_SHIFTS:
        _add(range_start + shift)

    if range_end - range_start > _RETRY_WINDOW_SECONDS:
        slide_start = max(0.0, range_start - _RETRY_SLIDE_MARGIN_SECONDS)
        slide_limit = min(max_start, max(slide_start, range_end - 1.0))
        current = slide_start
        while current <= slide_limit + 1e-6:
            _add(current)
            if len(starts) >= _MAX_RETRY_WINDOWS_PER_GROUP:
                break
            current += _RETRY_SLIDE_SECONDS

    return starts


def _retry_suspicious_records(
    model: Any,
    audio: Any,
    records: list[dict[str, Any]],
    transcribe_kwargs: dict[str, Any],
    cancel_event: threading.Event | None = None,
    suspect_indices: Iterable[int] | None = None,
) -> list[dict[str, Any]]:
    """Recover lyrics/speech swallowed by hallucinated 30s Whisper windows.

    Each suspicious group is re-transcribed from several shifted 30s slices of the
    already-decoded audio.  Recovered segments replace the hallucination only when
    they land inside the suspicious time range, are not themselves stock
    hallucinations, and do not duplicate a line that already exists next to it.
    """
    groups = _suspicious_groups(records, suspect_indices)
    if not groups:
        return records
    try:
        duration = len(audio) / 16000.0
    except Exception:
        return records
    if duration <= 0:
        return records

    replacements: dict[int, list[dict[str, Any]]] = {}
    for indices in groups[:_MAX_RETRY_GROUPS]:
        if cancel_event is not None and cancel_event.is_set():
            raise SubtitleGenerationCancelled("已取消字幕生成")
        first = records[indices[0]]
        last = records[indices[-1]]
        try:
            range_start = float(first.get("start", 0.0))
            range_end = float(last.get("end", 0.0))
        except (TypeError, ValueError):
            continue
        if range_end <= range_start:
            continue
        group_set = set(indices)
        neighbours = [
            (i, r)
            for i, r in enumerate(records)
            if i not in group_set
            and (
                abs(float(r.get("start", 0.0)) - range_end) < 12.0
                or abs(range_start - float(r.get("end", 0.0))) < 12.0
            )
        ]

        def _overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
            try:
                return min(float(a.get("end", 0.0)), float(b.get("end", 0.0))) - max(
                    float(a.get("start", 0.0)), float(b.get("start", 0.0))
                )
            except (TypeError, ValueError):
                return 0.0

        attempts: list[list[dict[str, Any]]] = []
        for window_start in _retry_window_starts(range_start, range_end, duration):
            if cancel_event is not None and cancel_event.is_set():
                raise SubtitleGenerationCancelled("已取消字幕生成")
            window_end = min(duration, window_start + _RETRY_WINDOW_SECONDS)
            if window_end - window_start < 2.0:
                continue
            if window_end <= range_start or window_start >= range_end:
                continue
            start_sample = int(round(window_start * 16000))
            end_sample = int(round(window_end * 16000))
            clip = audio[start_sample:end_sample]
            try:
                seg_iter, _info = model.transcribe(clip, **transcribe_kwargs)
                retry_segments = list(seg_iter)
            except SubtitleGenerationCancelled:
                raise
            except Exception:
                continue
            candidates: list[dict[str, Any]] = []
            for seg in retry_segments:
                if cancel_event is not None and cancel_event.is_set():
                    raise SubtitleGenerationCancelled("已取消字幕生成")
                rec = _segment_record(seg, offset=window_start)
                rec["_window_start"] = window_start
                rec["_window_end"] = window_end
                text = rec["text"]
                if not text or _is_hallucination_text(text) or _is_stretched_hallucination(rec):
                    continue
                mid = (rec["start"] + rec["end"]) / 2.0
                if mid < range_start or mid > range_end:
                    continue
                if any(_texts_similar(text, c["text"]) for c in candidates):
                    continue
                # A shifted window can re-hear a shorter fragment of the real cue
                # that follows the suspicious span; keep the existing full cue.
                rec_text = _compact_text(text)
                if any(
                    _compact_text(str(neighbour.get("text", "")))
                    and rec_text in _compact_text(str(neighbour.get("text", "")))
                    and _overlap(rec, neighbour) > 0.2
                    for _neighbour_idx, neighbour in neighbours
                ):
                    continue
                candidates.append(rec)
            attempts.append(candidates)

        # Accept only text that appears in at least two shifted windows: a real
        # lyric is transcribed again by an overlapping shift, while a one-off
        # hallucination (e.g. "サブタイトル キミノミヤ") usually is not.
        def _support(attempt_idx: int, candidate: dict[str, Any]) -> int:
            text = candidate["text"]
            return sum(
                1
                for j, other in enumerate(attempts)
                if j != attempt_idx
                and any(_texts_similar(text, c["text"]) for c in other)
            )

        # Merge confirmed recoveries from every window (a long span may hide
        # several lines in different windows), preferring the longest complete
        # line and dropping overlapping duplicate fragments.
        confirmed: list[dict[str, Any]] = []
        for attempt_idx, candidates in enumerate(attempts):
            for candidate in candidates:
                if _support(attempt_idx, candidate) >= 1:
                    confirmed.append(candidate)
        # Stable sort: equal-length duplicates keep the earliest window in the
        # attempt order (the start-aligned shifts come first).
        confirmed.sort(key=lambda c: -len(_compact_text(c["text"])))
        def _windows_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
            try:
                return min(float(a["_window_end"]), float(b["_window_end"])) > max(
                    float(a["_window_start"]), float(b["_window_start"])
                )
            except (KeyError, TypeError, ValueError):
                return False

        best: list[dict[str, Any]] = []
        for candidate in confirmed:
            cand_text = _compact_text(candidate["text"])
            duplicated = False
            for existing in best:
                if not _texts_similar(cand_text, existing["text"]):
                    continue
                if _overlap(candidate, existing) > 0.2 or _windows_overlap(
                    candidate, existing
                ):
                    duplicated = True
                    break
            if not duplicated:
                best.append(candidate)

        if best:
            replacements[indices[0]] = best
            for idx in indices[1:]:
                replacements[idx] = []
            # A shifted window may recover a longer line that also includes the
            # next cue's text (e.g. "いつの日も君は僕の味方" vs "君は僕の味方");
            # drop that now-duplicated neighbour instead of showing both.
            for recovered in best:
                rec_text = _compact_text(recovered["text"])
                if not rec_text:
                    continue
                for neighbour_idx, neighbour in neighbours:
                    neighbour_text = _compact_text(str(neighbour.get("text", "")))
                    if (
                        not neighbour_text
                        or len(rec_text) <= len(neighbour_text)
                        or neighbour_text not in rec_text
                    ):
                        continue
                    if _overlap(recovered, neighbour) > 0.2:
                        replacements[neighbour_idx] = []
        else:
            # No speech could be recovered inside this span: remove known stock
            # hallucinations instead of showing them for their whole clamped span.
            for idx in indices:
                if _is_hallucination_text(str(records[idx].get("text", ""))) or _is_stretched_hallucination(
                    records[idx]
                ):
                    replacements[idx] = []

    if not replacements:
        return records
    recovered: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        if idx in replacements:
            recovered.extend(replacements[idx])
        else:
            recovered.append(record)
    return recovered


def segments_to_cues(
    segments: Iterable[Any],
    *,
    filter_hallucinations: bool = True,
    clamp_durations: bool = True,
) -> list[SubtitleCue]:
    """Convert faster-whisper segments (objects or dicts) into clean non-overlapping cues.

    Times are in seconds on faster-whisper segments; zero/negative duration segments are
    dropped, very short cues get a 200 ms minimum, and overlap with the next cue is trimmed
    so the player's cue lookup never prefers a stale line.  ``filter_hallucinations`` and
    ``clamp_durations`` can be disabled when the caller wants the LLM to see and flag
    suspicious lines first (``defer_retry``), keeping their raw spans for re-recognition.
    """
    cues: list[SubtitleCue] = []
    for seg in segments or []:
        text = _clean_segment_text(_segment_value(seg, "text", ""))
        if not text:
            continue
        try:
            start = float(_segment_value(seg, "start", 0.0) or 0.0)
            end = float(_segment_value(seg, "end", 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        # Whisper emits stock "thanks for watching" phrases over long instrumental or
        # silent stretches, flagged by a very high no_speech_prob.  Do NOT drop every
        # high-no_speech segment: singing/dialogue over loud BGM routinely reaches
        # 0.8-0.95 and would lose real lines.  Only drop known stock phrases, plus
        # everyday phrases that shockingly span a full 30s non-speech window.
        if filter_hallucinations:
            if _is_silence_hallucination(text, _segment_value(seg, "no_speech_prob", None)):
                continue
            if _is_stretched_hallucination({"start": start, "end": end, "text": text}):
                continue
        start_ms = max(0, int(round(start * 1000)))
        end_ms = max(start_ms + 200, int(round(end * 1000)))
        cues.append(SubtitleCue(start_ms=start_ms, end_ms=end_ms, text=text))

    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    cleaned: list[SubtitleCue] = []
    for cue in cues:
        if cleaned:
            prev = cleaned[-1]
            if cue.start_ms == prev.start_ms and cue.text == prev.text:
                prev.end_ms = max(prev.end_ms, cue.end_ms)
                continue
            if prev.end_ms > cue.start_ms:
                prev.end_ms = max(prev.start_ms + 150, cue.start_ms - 20)
            if prev.end_ms <= prev.start_ms:
                prev.end_ms = prev.start_ms + 150
        cleaned.append(cue)
    return clamp_long_cue_durations(cleaned) if clamp_durations else cleaned


def _require_faster_whisper():
    register_nvidia_dll_dirs()
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - exercised only when dependency missing
        raise SubtitleGenerationError(
            "未安装 faster-whisper，无法生成本地字幕。\n"
            "请在项目目录执行：\n"
            "  uv pip install --python .venv\\Scripts\\python.exe faster-whisper\n"
            "（或 .venv\\Scripts\\python.exe -m pip install faster-whisper）\n"
            f"原始错误：{exc}"
        ) from exc
    return WhisperModel


def _cuda_device_count() -> int:
    register_nvidia_dll_dirs()
    try:
        import ctranslate2  # type: ignore[import-not-found]

        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def load_whisper_model(
    model_size: str = DEFAULT_WHISPER_MODEL,
    device: str = DEFAULT_WHISPER_DEVICE,
) -> tuple[Any, str]:
    """Load a WhisperModel, preferring CUDA for 'auto' and falling back to CPU int8."""
    WhisperModel = _require_faster_whisper()
    requested = str(device or "auto").strip().lower()
    if requested not in ("auto", "cuda", "cpu"):
        requested = "auto"

    attempts: list[tuple[str, str]] = []
    if requested == "auto":
        if not _CUDA_RUNTIME_FAILED and _cuda_device_count() > 0:
            attempts.append(("cuda", "float16"))
        attempts.append(("cpu", "int8"))
    elif requested == "cuda":
        if not _CUDA_RUNTIME_FAILED:
            attempts.append(("cuda", "float16"))
        attempts.append(("cpu", "int8"))
    else:
        attempts.append(("cpu", "int8"))

    last_error: Exception | None = None
    for dev, compute_type in attempts:
        try:
            model = WhisperModel(model_size, device=dev, compute_type=compute_type)
            return model, dev
        except Exception as exc:  # CUDA DLL missing, OOM, model download failure, etc.
            last_error = exc
            continue
    raise SubtitleGenerationError(
        f"加载 Whisper 模型失败（{model_size} / {requested}）：{last_error}"
    )


def _transcribe_kwargs(language: str = "auto") -> dict[str, Any]:
    """Shared Whisper options for the initial pass and post-LLM re-recognition."""
    kwargs: dict[str, Any] = {
        # Keep Silero VAD disabled: it treats music/singing as non-speech (so concert
        # songs get no subtitles at all), and because its chunks are concatenated it
        # remaps timestamps across the removed audio, stretching one short line over
        # many minutes of silence. Without VAD, Whisper keeps the real timeline and
        # transcribes both spoken and sung sections.
        "vad_filter": False,
        "beam_size": 5,
        "condition_on_previous_text": False,
        # The default 0.6 drops an entire 30s window whenever singing over BGM is
        # misclassified as non-speech (no_speech_prob > 0.6 and low logprob).
        # Only skip windows the model is almost certain contain no speech.
        "no_speech_threshold": 0.95,
    }
    lang = normalize_generation_language(language)
    if lang != "auto":
        kwargs["language"] = lang
    return kwargs


def transcribe_video(
    video_path: str | Path,
    language: str = "auto",
    model_size: str = DEFAULT_WHISPER_MODEL,
    device: str = DEFAULT_WHISPER_DEVICE,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    cancel_event: threading.Event | None = None,
    model: Any | None = None,
    defer_retry: bool = False,
) -> GenerationResult:
    """Transcribe a video's audio into timed cues using faster-whisper.

    ``language`` may be ``"auto"``, ``"ja"`` or ``"en"``.  With ``"auto"`` the detected
    language is checked and unsupported languages raise a clear error (the player teaches
    English and Japanese).  Pass ``model`` to inject a preloaded/fake model in tests.
    ``defer_retry=True`` skips the heuristic shifted-window retry so the caller can run
    it after the LLM returns the cues it considers problematic.
    """
    # Validate the language early, before loading a model.
    normalize_generation_language(language)
    vp = Path(video_path)
    if not vp.is_file():
        raise SubtitleGenerationError(f"找不到视频文件：{vp}")

    global _CUDA_RUNTIME_FAILED
    lang = normalize_generation_language(language)
    resolved_device = str(device or DEFAULT_WHISPER_DEVICE)
    injected_model = model is not None

    if model is None:
        if status_callback:
            status_callback(
                f"正在加载 Whisper 模型「{model_size}」（首次使用会自动下载模型文件，请稍候）..."
            )
        model, resolved_device = load_whisper_model(model_size, device)
        if status_callback:
            status_callback(f"正在识别语音（{language_label(lang)}，设备：{resolved_device}）...")

    if cancel_event is not None and cancel_event.is_set():
        raise SubtitleGenerationCancelled("已取消字幕生成")

    kwargs = _transcribe_kwargs(lang)

    def _collect_segments(active_model: Any) -> tuple[Any, list[Any]]:
        segments, active_info = active_model.transcribe(str(vp), **kwargs)
        collected: list[Any] = []
        try:
            active_duration = float(getattr(active_info, "duration", 0.0) or 0.0)
        except (TypeError, ValueError):
            active_duration = 0.0
        for seg in segments:
            if cancel_event is not None and cancel_event.is_set():
                raise SubtitleGenerationCancelled("已取消字幕生成")
            collected.append(seg)
            if progress_callback:
                try:
                    seg_end = float(getattr(seg, "end", 0.0) or 0.0)
                except (TypeError, ValueError):
                    seg_end = 0.0
                fraction = min(0.98, max(0.0, seg_end / active_duration)) if active_duration > 0 else 0.0
                progress_callback(
                    fraction,
                    _clean_segment_text(getattr(seg, "text", "")),
                    int(active_duration * 1000),
                )
        return active_info, collected

    try:
        info, raw_segments = _collect_segments(model)
    except SubtitleGenerationCancelled:
        raise
    except Exception as exc:
        # faster-whisper constructs a CUDA model fine even when cuBLAS/cuDNN are missing,
        # then fails on the first transcribe call with "Library cublas64_12.dll is not
        # found".  Retry once on CPU instead of surfacing this confusing CUDA error.
        if injected_model or str(resolved_device).lower() != "cuda":
            raise SubtitleGenerationError(f"调用语音识别失败：{exc}") from exc
        _CUDA_RUNTIME_FAILED = True
        if status_callback:
            status_callback(
                "GPU (CUDA) 运行库不可用（缺少 cublas/cudnn 等 DLL），已自动切换到 CPU 重新识别..."
            )
        try:
            model, resolved_device = load_whisper_model(model_size, "cpu")
            info, raw_segments = _collect_segments(model)
        except SubtitleGenerationCancelled:
            raise
        except Exception as cpu_exc:
            raise SubtitleGenerationError(f"调用语音识别失败（CPU）：{cpu_exc}") from cpu_exc

    detected = str(getattr(info, "language", "") or "").strip().lower()
    if lang == "auto":
        if detected and detected not in SUPPORTED_LANGUAGES:
            raise SubtitleGenerationError(
                f"语音识别检测到语言「{language_label(detected)}」({detected})，"
                "当前仅支持生成英语或日语字幕。可手动选择语言后重试。"
            )
        if not detected:
            detected = "en"
    else:
        detected = lang

    try:
        duration = float(getattr(info, "duration", 0.0) or 0.0)
    except (TypeError, ValueError):
        duration = 0.0

    if cancel_event is not None and cancel_event.is_set():
        raise SubtitleGenerationCancelled("已取消字幕生成")

    records = [_segment_record(seg) for seg in raw_segments]
    if not defer_retry:
        suspect_groups = _suspicious_groups(records)
        if suspect_groups:
            retry_audio = _decode_audio_for_retry(vp)
            if retry_audio is not None:
                if status_callback:
                    status_callback(
                        f"检测到 {len(suspect_groups)} 个疑似幻觉片段，正在偏移窗口重新识别..."
                    )
                retry_kwargs = dict(kwargs)
                retry_kwargs["language"] = detected
                try:
                    records = _retry_suspicious_records(
                        model, retry_audio, records, retry_kwargs, cancel_event=cancel_event
                    )
                finally:
                    del retry_audio

    if defer_retry:
        # Keep raw spans and suspicious lines so the LLM can flag them for targeted
        # re-recognition after it returns (and use the full audio range for retries).
        cues = segments_to_cues(
            records, filter_hallucinations=False, clamp_durations=False
        )
    else:
        cues = segments_to_cues(records)
    if not cues:
        raise SubtitleGenerationError("未识别到可用的语音内容（视频可能没有对白或音轨）。")

    if progress_callback:
        progress_callback(1.0, "", int(duration * 1000))

    return GenerationResult(
        cues=cues,
        language=detected,
        duration_ms=int(round(duration * 1000)),
        model=model_size,
        device=resolved_device,
        _whisper_model=model,
    )


def recheck_suspect_cues(
    video_path: str | Path,
    cues: Iterable[SubtitleCue],
    suspect_indices: Iterable[int] | None,
    *,
    model: Any,
    language: str,
    cancel_event: threading.Event | None = None,
    status_callback: StatusCallback | None = None,
) -> list[SubtitleCue]:
    """Re-transcribe the cue ranges the LLM marked as problematic.

    This is the old shifted-window recovery pass, moved to run after the LLM reply.
    ``suspect_indices=None`` keeps the original heuristic (known stock hallucination
    phrases) as a fallback when the LLM request failed.  Timings of unaffected cues are
    kept; recovered lines are converted back to non-overlapping cues.
    """
    original = list(cues or [])
    if not original:
        return []
    records = [
        {
            "start": max(0.0, cue.start_ms / 1000.0),
            "end": max(0.0, cue.end_ms / 1000.0),
            "text": cue.text,
        }
        for cue in original
    ]
    groups = _suspicious_groups(records, suspect_indices)
    if not groups:
        return original
    audio = _decode_audio_for_retry(video_path)
    if audio is None:
        return original
    if status_callback:
        count = sum(len(group) for group in groups)
        status_callback(f"AI 标记了 {count} 处疑似问题片段，正在重新识别音频...")
    retry_kwargs = _transcribe_kwargs(language)
    try:
        try:
            recovered = _retry_suspicious_records(
                model,
                audio,
                records,
                retry_kwargs,
                cancel_event=cancel_event,
                suspect_indices=suspect_indices,
            )
        except SubtitleGenerationCancelled:
            raise
        except Exception:
            return original
    finally:
        del audio
    if recovered is records:
        return original
    rechecked = segments_to_cues(recovered)
    return rechecked or original


def output_path_for_video(video_path: str | Path, language: str, output_dir: str | Path | None = None) -> Path:
    """Return the generated sidecar path, e.g. ``Movie.whisper.ja.srt``."""
    vp = Path(video_path)
    base_dir = Path(output_dir) if output_dir else vp.parent
    return base_dir / f"{vp.stem}.whisper.{language}.srt"


def _save_cues(cues: list[SubtitleCue], path: Path) -> None:
    save_subtitle_file(cues, path, include_secondary=False)


def _cues_differ(a: list[SubtitleCue], b: list[SubtitleCue]) -> bool:
    if len(a) != len(b):
        return True
    return any(
        (x.start_ms, x.end_ms, x.text) != (y.start_ms, y.end_ms, y.text)
        for x, y in zip(a, b)
    )


def _join_errors(existing: str, message: str) -> str:
    if not message:
        return existing
    return f"{existing}；{message}" if existing else message


def _heuristic_problem_indices(cues: Iterable[SubtitleCue]) -> list[int]:
    """Cue indices the old local hallucination checks would have retried."""
    indices: list[int] = []
    for idx, cue in enumerate(cues):
        if _is_hallucination_text(cue.text) or _is_stretched_hallucination(
            {
                "start": cue.start_ms / 1000.0,
                "end": cue.end_ms / 1000.0,
                "text": cue.text,
            }
        ):
            indices.append(idx)
    return indices


def generate_subtitles_for_video(
    video_path: str | Path,
    language: str = "auto",
    model_size: str = DEFAULT_WHISPER_MODEL,
    device: str = DEFAULT_WHISPER_DEVICE,
    output_dir: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    cancel_event: threading.Event | None = None,
    model: Any | None = None,
    optimize_config: AiOptimizationConfig | None = None,
    media_title: str = "",
    media_metadata: dict[str, str] | None = None,
) -> GenerationResult:
    """Transcribe one video and save ``<video>.whisper.<lang>.srt`` next to it.

    This is the high-level entry point used by the Subtitle Studio UI and by callers that
    want a one-call "process video → subtitle file" function.  When ``optimize_config`` is
    enabled and has an OpenCode Go API key, the saved initial Whisper cues are sent to the
    LLM together with the media title, metadata and neighboring lines, and the file is
    replaced with the corrected text while keeping all original timings.  Lines the LLM
    flags as likely hallucinated/garbled are then re-transcribed by Whisper using the
    structured-window recovery pass (moved here from the pre-LLM transcript stage).
    Any AI failure leaves the initial Whisper subtitles in place (with the previous
    heuristic recovery used as a fallback).
    """
    ai_requested = bool(
        optimize_config is not None
        and optimize_config.enabled
        and optimize_config.ready
    )
    transcribe_options: dict[str, Any] = {
        "video_path": video_path,
        "language": language,
        "model_size": model_size,
        "device": device,
        "progress_callback": progress_callback,
        "status_callback": status_callback,
        "cancel_event": cancel_event,
        "model": model,
    }
    if ai_requested:
        transcribe_options["defer_retry"] = True
    result = transcribe_video(**transcribe_options)
    out_path = output_path_for_video(video_path, result.language, output_dir=output_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_subtitle_file(result.cues, out_path, include_secondary=False)
    result.output_path = out_path

    if optimize_config is not None and optimize_config.enabled:
        problem_indices: list[int] = []
        if not optimize_config.ready:
            result.ai_error = "未配置 OpenCode Go API Key，已跳过 AI 优化"
        else:
            local_heuristic_indices = _heuristic_problem_indices(result.cues)
            if status_callback:
                status_callback(
                    f"初版字幕已保存（{len(result.cues)} 句），正在请求 AI 优化字幕..."
                )
            fallback_title = str(media_title or Path(video_path).stem)
            try:
                optimization = optimize_subtitles(
                    result.cues,
                    config=optimize_config,
                    language=result.language,
                    title=fallback_title,
                    metadata=media_metadata or {},
                    status_callback=status_callback,
                    cancel_event=cancel_event,
                )
            except AiSubtitleOptimizationCancelled as exc:
                raise SubtitleGenerationCancelled("已取消字幕生成") from exc
            except Exception as exc:  # noqa: BLE001 - keep the initial Whisper subtitles
                result.ai_error = str(exc) or exc.__class__.__name__
            else:
                result.ai_error = optimization.error
                problem_indices = list(optimization.problem_indices)
                if optimization.optimized_batches > 0:
                    result.ai_optimized = True
                    result.ai_changed_count = optimization.changed_count
                    if optimization.changed_count > 0:
                        if cancel_event is not None and cancel_event.is_set():
                            raise SubtitleGenerationCancelled("已取消字幕生成")
                        try:
                            _save_cues(optimization.cues, out_path)
                        except Exception as exc:  # noqa: BLE001 - initial SRT stays valid
                            result.ai_error = _join_errors(
                                result.ai_error, f"保存 AI 优化字幕失败：{exc}"
                            )
                            result.ai_optimized = False
                            result.ai_changed_count = 0
                        else:
                            result.cues = optimization.cues

            # Run the old shifted-window recovery pass after the LLM returns,
            # targeting the union of the LLM's flagged ids and local hallucination
            # checks (so AI failure still falls back to the previous recovery).
            target_indices = sorted(
                set(problem_indices)
                | set(local_heuristic_indices)
                | set(_heuristic_problem_indices(result.cues))
            )
            whisper_model = getattr(result, "_whisper_model", None)
            try:
                if target_indices and whisper_model is not None:
                    if status_callback:
                        source = "AI 标记" if problem_indices else "本地规则检测"
                        status_callback(
                            f"{source}了 {len(target_indices)} 处疑似问题片段，正在重新识别音频..."
                        )
                    rechecked = recheck_suspect_cues(
                        video_path,
                        result.cues,
                        target_indices,
                        model=whisper_model,
                        language=result.language,
                        cancel_event=cancel_event,
                    )
                    result.ai_rechecked_count = len(target_indices)
                    if _cues_differ(result.cues, rechecked):
                        _save_cues(rechecked, out_path)
                        result.cues = rechecked
                elif target_indices:
                    result.ai_error = _join_errors(
                        result.ai_error, "缺少语音模型，无法重新识别标记的问题片段"
                    )
            except SubtitleGenerationCancelled:
                raise
            except Exception as exc:  # noqa: BLE001 - keep optimized/initial cues
                result.ai_error = _join_errors(
                    result.ai_error, f"重新识别问题片段失败：{exc}"
                )

        # Deferred cues keep their raw Whisper spans until after the AI/recheck pass;
        # apply the normal plausible-duration cap before handing the result back.
        normalized = clamp_long_cue_durations(result.cues)
        if _cues_differ(result.cues, normalized):
            try:
                _save_cues(normalized, out_path)
            except Exception as exc:  # noqa: BLE001 - keep cues already written
                result.ai_error = _join_errors(result.ai_error, f"保存字幕失败：{exc}")
            else:
                result.cues = normalized

        if result.ai_optimized:
            if status_callback:
                extra = (
                    f"，重新识别 {result.ai_rechecked_count} 处问题片段"
                    if result.ai_rechecked_count
                    else ""
                )
                if result.ai_error:
                    status_callback(
                        f"AI 优化部分完成（修改 {result.ai_changed_count} 处{extra}）：{result.ai_error}"
                    )
                elif result.ai_changed_count or result.ai_rechecked_count:
                    status_callback(
                        f"AI 优化完成：共校正 {result.ai_changed_count} 处字幕{extra}"
                    )
                else:
                    status_callback("AI 优化完成：未发现需要修改的内容")
        elif result.ai_error and status_callback:
            status_callback(f"AI 优化未应用，已保留 Whisper 初版：{result.ai_error}")
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI: ``python -m local_language_reactor.subtitles.generator video.mp4 -l ja``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="从视频/音频生成英语或日语 SRT 字幕（faster-whisper 本地识别）"
    )
    parser.add_argument("video", help="输入视频或音频文件路径")
    parser.add_argument(
        "-l", "--language", default="auto", choices=("auto", "en", "ja"),
        help="识别语言：auto（自动检测，仅接受英语/日语）、en、ja（默认 auto）",
    )
    parser.add_argument(
        "-m", "--model", default=DEFAULT_WHISPER_MODEL,
        help=f"Whisper 模型：{', '.join(WHISPER_MODEL_CHOICES)}（默认 {DEFAULT_WHISPER_MODEL}）",
    )
    parser.add_argument(
        "-d", "--device", default=DEFAULT_WHISPER_DEVICE, choices=("auto", "cuda", "cpu"),
        help="计算设备（默认 auto：优先 GPU，失败回退 CPU）",
    )
    parser.add_argument("-o", "--output-dir", default="", help="输出目录（默认与视频同目录）")
    args = parser.parse_args(argv)

    def _progress(fraction: float, text: str, _duration_ms: int) -> None:
        pct = int(round(max(0.0, min(1.0, fraction)) * 100))
        line = f"\r[{pct:3d}%] {text[-60:]:<60}"
        print(line, end="", flush=True)

    def _status(message: str) -> None:
        print(f"\n{message}", flush=True)

    try:
        result = generate_subtitles_for_video(
            args.video,
            language=args.language,
            model_size=args.model,
            device=args.device,
            output_dir=args.output_dir or None,
            progress_callback=_progress,
            status_callback=_status,
        )
    except SubtitleGenerationError as exc:
        print(f"\n字幕生成失败：{exc}", flush=True)
        return 2
    print(
        f"\n完成：{len(result.cues)} 句语言={language_label(result.language)} "
        f"模型={result.model} 设备={result.device}\n输出：{result.output_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - manual CLI entry
    raise SystemExit(main())


__all__ = [
    "DEFAULT_WHISPER_DEVICE",
    "DEFAULT_WHISPER_MODEL",
    "GenerationResult",
    "LANGUAGE_LABELS",
    "SUPPORTED_LANGUAGES",
    "SubtitleGenerationCancelled",
    "SubtitleGenerationError",
    "WHISPER_DEVICE_CHOICES",
    "WHISPER_MODEL_CHOICES",
    "generate_subtitles_for_video",
    "is_faster_whisper_available",
    "language_label",
    "load_whisper_model",
    "normalize_generation_language",
    "output_path_for_video",
    "recheck_suspect_cues",
    "segments_to_cues",
    "transcribe_video",
]

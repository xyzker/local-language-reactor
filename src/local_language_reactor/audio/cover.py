"""Extract album cover art from music files (embedded tags or folder sidecar images)."""

from __future__ import annotations

import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
_SIDECAR_COVER_STEMS = ("cover", "folder", "album", "front")
_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_STEMS = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def sanitize_cover_stem(name: object) -> str:
    """Return a Windows-safe file stem for an album-based cover image name."""
    stem = _INVALID_FILENAME_CHARS_RE.sub("_", str(name or "").strip()).strip(" .")
    if not stem:
        return ""
    if stem.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        stem = f"_{stem}"
    return stem


def extract_album_art(
    path: str | Path,
    max_size: int = 1200,
    *,
    album: str = "",
) -> QImage | None:
    """Return the embedded album cover (or a same-folder cover image) as a QImage.

    Embedded art is read with PyAV, which is already a project dependency for Whisper.
    MP3 ID3 APIC, FLAC PICTURE, MP4/M4A ``covr`` and Ogg picture streams are all exposed
    as attached-picture video streams by FFmpeg/PyAV.  When no embedded art exists,
    sidecar images are tried: ``<song>.<ext>``, ``<album>.<ext>`` (shared by every track
    in the album folder) and common names such as ``cover.jpg`` / ``folder.png``.
    """
    p = Path(path)
    image = _extract_embedded_cover(p, max_size=max_size)
    if image is not None:
        return image
    album_name = str(album or "").strip() or _read_album_name(p)
    return _load_sidecar_cover(p, max_size=max_size, album=album_name)


def _read_album_name(path: Path) -> str:
    """Best-effort album name from embedded tags or the sidecar LRC metadata."""
    try:
        from local_language_reactor.audio.tags import read_audio_tags

        album = str(read_audio_tags(path).get("album") or "").strip()
        if album:
            return album
    except Exception:
        pass
    try:
        import av

        try:
            container = av.open(str(path), metadata_errors="replace")
        except TypeError:
            container = av.open(str(path))
        with container:
            metadata = container.metadata or {}
            value = str(metadata.get("album") or "").strip()
            if value:
                return value
    except Exception:
        pass
    lrc_path = path.with_suffix(".lrc")
    if lrc_path.is_file():
        try:
            from local_language_reactor.subtitles.lyrics import load_lrc_metadata

            meta = load_lrc_metadata(lrc_path)
            album = str(meta.get("al") or meta.get("album") or "").strip()
            if album:
                return album
        except Exception:
            pass
    return ""


def _is_attached_picture(stream: object) -> bool:
    try:
        disposition = getattr(stream, "disposition", 0)
        if getattr(disposition, "attached_pic", 0):
            return True
        return bool(int(disposition) & 1024)  # AV_DISPOSITION_ATTACHED_PIC
    except Exception:
        return False


def _frame_to_qimage(frame: object, max_size: int) -> QImage | None:
    try:
        width = int(getattr(frame, "width", 0) or 0)
        height = int(getattr(frame, "height", 0) or 0)
        if width <= 0 or height <= 0:
            return None
        if max_size > 0 and max(width, height) > max_size:
            scale = max_size / float(max(width, height))
            width = max(1, int(round(width * scale)))
            height = max(1, int(round(height * scale)))
        rgb = frame.reformat(width=width, height=height, format="rgb24")
        plane = rgb.planes[0]
        data = bytes(plane)
        image = QImage(
            data,
            int(rgb.width),
            int(rgb.height),
            int(plane.line_size),
            QImage.Format.Format_RGB888,
        ).copy()
        return image if not image.isNull() else None
    except Exception:
        return None


def _extract_embedded_cover(path: Path, max_size: int = 1200) -> QImage | None:
    if not path.is_file():
        return None
    try:
        import av
    except Exception:
        return None
    try:
        try:
            container = av.open(str(path), metadata_errors="replace")
        except TypeError:
            container = av.open(str(path))
        with container:
            streams = list(container.streams.video)
            if not streams:
                return None
            # Prefer the attached-picture stream over any real video stream.
            streams.sort(key=lambda stream: 0 if _is_attached_picture(stream) else 1)
            for stream in streams:
                try:
                    for frame in container.decode(stream):
                        image = _frame_to_qimage(frame, max_size)
                        if image is not None:
                            return image
                        break  # only the first frame of a cover stream matters
                except Exception:
                    continue
    except Exception:
        return None
    return None


def _load_sidecar_cover(path: Path, max_size: int = 1200, *, album: str = "") -> QImage | None:
    candidates: list[Path] = []
    for ext in _IMAGE_EXTENSIONS:
        candidates.append(path.with_suffix(ext))
    album_stem = sanitize_cover_stem(album)
    if album_stem:
        for ext in _IMAGE_EXTENSIONS:
            candidates.append(path.parent / f"{album_stem}{ext}")
    for stem in _SIDECAR_COVER_STEMS:
        for ext in _IMAGE_EXTENSIONS:
            candidates.append(path.parent / f"{stem}{ext}")
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen or not candidate.is_file():
            continue
        seen.add(resolved)
        image = QImage(str(candidate))
        if image.isNull():
            continue
        if max_size > 0 and max(image.width(), image.height()) > max_size:
            image = image.scaled(
                max_size,
                max_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        return image
    return None

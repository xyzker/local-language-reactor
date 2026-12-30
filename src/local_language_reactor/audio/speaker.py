"""Word & sentence pronunciation player: cached dictionary MP3 via QMediaPlayer + Qt/Windows TTS fallback."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import threading
from pathlib import Path
from urllib.parse import quote

import httpx
from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer

from local_language_reactor.dictionary.japanese import kana_pronunciation, is_japanese_text

try:
    from PySide6.QtTextToSpeech import QTextToSpeech
except Exception:
    QTextToSpeech = None  # type: ignore[assignment]


class PronunciationPlayer(QObject):
    """Plays English word/sentence audio using real dictionary MP3s with local TTS fallback."""

    _audio_ready = Signal(int, str, float)
    _audio_failed = Signal(int, str, str, float)

    def __init__(self, cache_dir: Path, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.cache_dir = cache_dir / "audio_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._play_seq = 0
        self._current_tts_fallback: tuple[int, str, str, float] | None = None
        self._player = QMediaPlayer(self)
        self._audio_out = QAudioOutput(self)
        self._audio_out.setVolume(0.95)
        self._player.setAudioOutput(self._audio_out)
        self._media_devices = QMediaDevices(self)
        self._media_devices.audioOutputsChanged.connect(self._sync_audio_output)
        self._player.errorOccurred.connect(self._on_player_error)

        self._tts = None
        if QTextToSpeech is not None:
            try:
                engines = QTextToSpeech.availableEngines()
                if engines:
                    self._tts = QTextToSpeech(engines[0], self)
            except Exception:
                self._tts = None

        self._client = httpx.Client(
            timeout=3.5,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LocalLanguageReactor/1.0"},
        )

        self._audio_ready.connect(self._on_audio_ready)
        self._audio_failed.connect(self._on_audio_failed)

    def _sync_audio_output(self) -> None:
        try:
            default_dev = QMediaDevices.defaultAudioOutput()
            if not default_dev.isNull() and self._audio_out.device() != default_dev:
                self._audio_out.setDevice(default_dev)
            self._audio_out.setMuted(False)
            self._audio_out.setVolume(0.95)
        except Exception:
            pass

    def _on_player_error(self, _err, _msg: str) -> None:
        fb = self._current_tts_fallback
        self._current_tts_fallback = None
        if fb is not None and fb[0] == self._play_seq:
            _, text, accent, rate = fb
            self._speak_tts(text, accent, rate)

    def stop(self) -> None:
        self._play_seq += 1
        self._current_tts_fallback = None
        try:
            self._player.stop()
        except Exception:
            pass
        if self._tts is not None:
            try:
                self._tts.stop()
            except Exception:
                pass

    def pronounce(
        self,
        text: str,
        audio_url: str = "",
        accent: str = "us",
        rate: float = 1.0,
        engine: str = "auto",
    ) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        self.stop()
        seq = self._play_seq
        rate = min(1.5, max(0.6, float(rate)))

        is_ja = is_japanese_text(clean)
        spoken = clean
        if is_ja:
            kana = kana_pronunciation(clean)
            if kana:
                spoken = kana

        if engine == "tts":
            self._speak_tts(spoken, accent, rate)
            return

        self._current_tts_fallback = (seq, spoken, accent, rate)

        urls: list[str] = []
        if audio_url:
            urls.append(audio_url)
        if is_ja:
            ja_url = f"https://dict.youdao.com/dictvoice?audio={quote(spoken)}&le=jap"
            if ja_url not in urls:
                urls.append(ja_url)
            # Youdao only serves dictionary headwords; use Google TTS for phrases/sentences.
            for host in ("translate.google.com", "translate.googleapis.com"):
                google_url = (
                    f"https://{host}/translate_tts?ie=UTF-8&client=tw-ob&tl=ja"
                    f"&q={quote(spoken)}"
                )
                if google_url not in urls:
                    urls.append(google_url)
        else:
            voice_type = 1 if accent == "uk" else 2
            youdao_url = f"https://dict.youdao.com/dictvoice?audio={quote(clean)}&type={voice_type}"
            if youdao_url not in urls:
                urls.append(youdao_url)

        thread = threading.Thread(
            target=self._download_and_play,
            args=(seq, spoken, urls, accent, rate),
            daemon=True,
        )
        thread.start()

    def _download_and_play(self, seq: int, text: str, urls: list[str], accent: str, rate: float) -> None:
        for url in urls:
            if seq != self._play_seq:
                return
            key = hashlib.sha1(url.encode("utf-8")).hexdigest()
            cached = self.cache_dir / f"{key}.mp3"
            if cached.exists() and cached.stat().st_size > 256:
                self._audio_ready.emit(seq, str(cached), rate)
                return
            try:
                resp = self._client.get(url)
                if resp.status_code == 200 and len(resp.content) > 256:
                    cached.write_bytes(resp.content)
                    if seq == self._play_seq:
                        self._audio_ready.emit(seq, str(cached), rate)
                    return
            except Exception:
                continue

        if seq == self._play_seq:
            self._audio_failed.emit(seq, text, accent, rate)

    def _on_audio_ready(self, seq: int, path: str, rate: float) -> None:
        if seq != self._play_seq:
            return
        self._sync_audio_output()
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(path))
        self._player.setPlaybackRate(rate)
        self._player.play()

    def _on_audio_failed(self, seq: int, text: str, accent: str, rate: float) -> None:
        if seq != self._play_seq:
            return
        self._current_tts_fallback = None
        self._speak_tts(text, accent, rate)

    def _speak_tts(self, text: str, accent: str, rate: float) -> None:
        is_ja = is_japanese_text(text)
        if self._tts is not None:
            try:
                voices = self._tts.availableVoices()
                target_lang = "ja_JP" if is_ja else ("en_GB" if accent == "uk" else "en_US")
                selected = None
                for v in voices:
                    loc = v.locale().name()
                    if loc.lower().startswith(target_lang.lower()):
                        selected = v
                        break
                if selected is None:
                    prefix = "ja" if is_ja else "en"
                    for v in voices:
                        if v.locale().name().lower().startswith(prefix):
                            selected = v
                            break
                if selected is not None:
                    self._tts.setVoice(selected)
                    # Qt rate range is [-1.0, 1.0]
                    self._tts.setRate(max(-0.8, min(0.8, (rate - 1.0) * 0.9)))
                    self._tts.say(text)
                    return
                # Never say Japanese/English text with an unrelated default voice
                # (e.g. a Chinese system voice); fall back to Windows SAPI below.
            except Exception:
                pass

        # Fallback to Windows System.Speech if QtTextToSpeech is unavailable
        if sys.platform == "win32":
            threading.Thread(
                target=self._speak_windows_sapi,
                args=(text, rate, "ja" if is_ja else "en"),
                daemon=True,
            ).start()

    @staticmethod
    def _speak_windows_sapi(text: str, rate: float, lang: str = "en") -> None:
        safe = text.replace("'", " ")
        sapi_rate = max(-5, min(5, round((rate - 1.0) * 5)))
        target = "ja" if lang == "ja" else "en"
        select_voice = (
            "$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like '"
            + target
            + "*' } | Select-Object -First 1; "
            "if (-not $v) { exit 0 }; "
            "$s.SelectVoice($v.VoiceInfo.Name); "
        )
        ps = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            + select_voice
            + f"$s.Rate = {sapi_rate}; "
            f"$s.Speak('{safe}')"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception:
            pass

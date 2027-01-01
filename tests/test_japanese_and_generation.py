"""Tests for Japanese learning support and local Whisper subtitle generation."""

import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from local_language_reactor.config import AppSettings, LocalStore
from local_language_reactor.dictionary import japanese as ja
from local_language_reactor.dictionary.romaji import (
    format_reading_with_romaji,
    kana_to_romaji,
)
from local_language_reactor.dictionary.service import (
    CACHE_VERSION,
    JA_CACHE_REVISION,
    DictionaryService,
    ExampleSentence,
    MeaningGroup,
    WordEntry,
    build_youdao_ja_voice_url,
)
from local_language_reactor.dictionary.tokenizer import (
    count_phrase_words,
    phrase_span_runs,
    resolve_text_language,
    saved_phrase_parts,
    tokenize_text,
)
from local_language_reactor.subtitles import generator as gen
from local_language_reactor.subtitles.generator import (
    SubtitleGenerationCancelled,
    SubtitleGenerationError,
    generate_subtitles_for_video,
    load_whisper_model,
    segments_to_cues,
    transcribe_video,
)
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleSearchResult
from local_language_reactor.subtitles.parser import (
    _guess_language_from_name,
    detect_language_from_cues,
    load_subtitle_file,
    parse_subtitle_text,
    split_bilingual_lines,
)
from local_language_reactor.subtitles.searcher import SubtitleSearcher, _assrt_web_language_label


# -------------------- Japanese tokenizer / de-inflection --------------------
def test_japanese_helpers_and_segmentation():
    assert ja.is_japanese_text("こんにちは")
    assert ja.is_japanese_text("学校")
    assert not ja.is_japanese_text("Hello world")
    assert resolve_text_language("こんにちは。", "auto") == "ja"
    assert resolve_text_language("Hello.", "auto") == "en"
    assert resolve_text_language("こんにちは。", "en") == "en"

    words = ja.split_words("私は学生です。")
    assert "私" in words and "は" in words and "学生" in words and "です" in words
    assert "。" not in words

    assert ja.deinflect("食べました")[0] == "食べる"
    assert "行く" in ja.deinflect("行って")
    assert "する" in ja.deinflect("しています")
    assert ja.has_kanji("食べる")
    assert ja.is_kana_only("たべる")
    assert ja.to_hiragana("タベル") == "たべる"


def test_japanese_reading_romaji_display():
    assert kana_to_romaji("たべる") == "taberu"
    assert kana_to_romaji("いく") == "iku"
    assert kana_to_romaji("がっこう") == "gakkou"
    assert kana_to_romaji("まっちゃ") == "matcha"
    assert kana_to_romaji("コーヒー") == "koohii"
    assert kana_to_romaji("しんよう") == "shin'you"
    assert kana_to_romaji("ふぁいる") == "fairu"
    assert kana_to_romaji("ヴァイオリン") == "vaiorin"

    assert format_reading_with_romaji("たべる", "食べる") == "たべる (taberu)"
    assert format_reading_with_romaji("は", "は") == "は (wa)"
    assert format_reading_with_romaji("は", "葉") == "は (ha)"
    assert format_reading_with_romaji("こんにちは", "こんにちは") == "こんにちは (konnichiwa)"
    assert format_reading_with_romaji("/həˈloʊ/", "hello") == "/həˈloʊ/"

    assert ja.kana_reading("投げ捨てる") == "なげすてる"
    assert ja.kana_reading("こんにちは") == "こんにちは"
    assert ja.kana_pronunciation("は") == "わ"
    assert ja.kana_pronunciation("へ") == "え"
    assert ja.kana_pronunciation("を") == "お"
    assert ja.kana_pronunciation("こんにちは") == "こんにちわ"


def test_speaker_uses_japanese_spoken_kana_and_never_default_chinese_voice(tmp_path, monkeypatch):
    _make_app()
    from local_language_reactor.audio.speaker import PronunciationPlayer

    spk = PronunciationPlayer(tmp_path)
    tts_texts: list[str] = []
    monkeypatch.setattr(spk, "_speak_tts", lambda text, accent, rate: tts_texts.append(text))
    spk.pronounce("は", engine="tts")
    assert tts_texts == ["わ"]

    captured: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(
        spk,
        "_download_and_play",
        lambda _seq, text, urls, _accent, _rate: captured.append((text, urls)),
    )
    spk.pronounce("投げ捨てたなら")
    deadline = time.time() + 2
    while not captured and time.time() < deadline:
        time.sleep(0.01)
    spk.stop()
    assert captured
    assert captured[0][0] == "なげすてたなら"
    assert any("translate.google.com/translate_tts" in url and "tl=ja" in url for url in captured[0][1])

    class _Locale:
        @staticmethod
        def name() -> str:
            return "zh_CN"

    class _Voice:
        @staticmethod
        def locale() -> _Locale:
            return _Locale()

    class _FakeTts:
        def __init__(self) -> None:
            self.said: list[str] = []

        @staticmethod
        def availableVoices() -> list[_Voice]:
            return [_Voice()]

        @staticmethod
        def setVoice(_voice: _Voice) -> None:
            pass

        @staticmethod
        def setRate(_rate: float) -> None:
            pass

        def say(self, text: str) -> None:
            self.said.append(text)

    fake_tts = _FakeTts()
    spk._tts = fake_tts
    monkeypatch.setattr(PronunciationPlayer, "_speak_windows_sapi", staticmethod(lambda *_a, **_k: None))
    spk._speak_tts("は", "us", 1.0)
    assert fake_tts.said == []


def test_japanese_tokenizer_and_saved_phrases():
    tokens = tokenize_text("私は学生です。", "ja")
    assert [t.kind for t in tokens] == ["word", "word", "word", "word", "text"]
    assert [t.normalized for t in tokens if t.kind == "word"] == ["私", "は", "学生", "です"]
    assert "".join(t.value for t in tokens) == "私は学生です。"

    # Auto mode resolves per cue.
    assert tokenize_text("こんにちは", "auto")[0].kind == "word"
    assert [t.kind for t in tokenize_text("Hello!", "auto")] == ["word", "text"]

    assert count_phrase_words("勉強しています") >= 2
    assert count_phrase_words("look forward to") == 3

    phrase_parts = saved_phrase_parts({"勉強しています", "a little bit"})
    assert ("勉強", "しています") in phrase_parts or ("勉強しています",) in phrase_parts
    assert ("a", "little", "bit") in phrase_parts

    words = [t.normalized for t in tokens if t.kind == "word"]
    runs = phrase_span_runs(words, saved_phrase_parts({"私は"}))
    assert runs == [[0, 1]]


def test_japanese_segmentation_keeps_sentence_words_apart():
    # Regression: kana tail merging used to swallow whole sentences into one token.
    words = [t.normalized for t in tokenize_text("あなたはもういらない", "ja") if t.kind == "word"]
    assert words == ["あなた", "は", "もう", "いらない"]

    words = [t.normalized for t in tokenize_text("何をしているんですか", "ja") if t.kind == "word"]
    assert words == ["何", "を", "している", "ん", "です", "か"]

    words = [t.normalized for t in tokenize_text("行ったことがない", "ja") if t.kind == "word"]
    assert words == ["行った", "こと", "が", "ない"]

    # Real conjugation tails still re-join into one lookup word.
    for text, expected in [
        ("食べました", "食べました"),
        ("使っています", "使っています"),
        ("帰らなければ", "帰らなければ"),
        ("高くない", "高くない"),
        ("しなければならない", "しなければ|ならない"),
        ("学生だった", "学生|だった"),
    ]:
        words = [t.normalized for t in tokenize_text(text, "ja") if t.kind == "word"]
        assert "|".join(words) == expected


def test_japanese_grammar_glossary():
    hit = ja.lookup_glossary("は")
    assert hit is not None and hit["pos"] == "助词"
    assert "主题" in hit["meanings"][0]
    assert ja.lookup_glossary("食べる") is None


# -------------------- Parser / language detection --------------------
def test_japanese_bilingual_parsing_and_detection():
    assert split_bilingual_lines("愛してる\n我爱你") == ("愛してる", "我爱你")
    assert split_bilingual_lines("Hello world\n你好，世界！") == ("Hello world", "你好，世界！")

    cues = parse_subtitle_text(
        "1\n00:00:01,000 --> 00:00:02,000\n愛してる\n我爱你\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\n今日はいい天気ですね\n"
    )
    assert len(cues) == 2
    assert cues[0].text == "愛してる"
    assert cues[0].secondary_text == "我爱你"
    assert detect_language_from_cues(cues) == "ja"
    assert _guess_language_from_name("Movie.whisper.ja.srt") == "ja"
    assert _guess_language_from_name("Movie.whisper.en.srt") == "en"


# -------------------- Japanese dictionary service --------------------
def test_japanese_dictionary_glossary_and_cache(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    called: list[str] = []

    def fake_fetch(url: str):
        called.append(url)
        if "jsonapi" in url and "le=jap" in url:
            q = parse_qs(urlparse(url).query).get("q", [""])[0]
            if q == "食べる":
                return {
                    "jc": {
                        "word": [
                            {
                                "origin": "食べる",
                                "return-phrase": {"l": {"i": "たべる"}},
                                "trs": [{"pos": "動詞", "tr": [{"l": {"i": ["吃，食"]}}]}],
                            }
                        ]
                    },
                    "blng_sents_part": {
                        "sentence-pair": [
                            {"sentence": "ご飯を食べる。", "sentence-translation": "吃饭。"}
                        ]
                    },
                }
        return None

    monkeypatch.setattr(svc, "_fetch_json", fake_fetch)

    # Grammar glossary is answered locally without any request.
    particle = svc.lookup_word("は")
    assert particle is not None
    assert particle.lang == "ja"
    assert particle.source == "ja-grammar"
    assert particle.reading == "は"
    assert parse_qs(urlparse(particle.audio_url).query).get("audio") == ["わ"]
    assert "主题" in particle.chinese_summary
    assert called == []

    # Conjugated verb de-inflects to 食べる, reads kana and caches separately from English.
    entry = svc.lookup_word("食べました")
    assert entry is not None
    assert entry.lang == "ja"
    assert entry.lemma == "食べる"
    assert entry.reading == "たべる"
    assert entry.phonetic == "たべる"
    assert entry.source == "ja"
    assert "吃" in entry.chinese_summary
    assert entry.examples and "ご飯を食べる" in entry.examples[0].en
    assert entry.audio_url == build_youdao_ja_voice_url("たべる")
    assert "le=jap" in entry.audio_url

    calls_before = len(called)
    cached = svc.lookup_word("食べました", accent="uk")
    assert cached is not None
    assert cached.source == "cache"
    assert cached.lang == "ja" and cached.reading == "たべる"
    assert len(called) == calls_before


def test_japanese_dictionary_uses_suggest_for_missing_headword(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    def fake_fetch(url: str):
        if "suggest" in url:
            q = parse_qs(urlparse(url).query).get("q", [""])[0]
            if q == "行く":
                return {
                    "data": {
                        "entries": [
                            {"entry": "行く", "show": "行く|いく", "explain": "【动】去；走"}
                        ]
                    }
                }
        return None

    monkeypatch.setattr(svc, "_fetch_json", fake_fetch)
    entry = svc.lookup_word("行きました")
    assert entry is not None
    assert entry.lemma == "行く"
    assert entry.reading == "いく"
    assert "去" in entry.chinese_summary


def test_japanese_cached_entry_gets_missing_reading_and_speakable_audio(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    # Simulate an old cached particle (no reading, audio canonically pointed at は).
    svc._persisted_cache["ja:は"] = {
        "v": CACHE_VERSION,
        "jaRev": JA_CACHE_REVISION,
        "word": "は",
        "lang": "ja",
        "reading": "",
        "audioUs": build_youdao_ja_voice_url("は"),
        "audioUk": build_youdao_ja_voice_url("は"),
        "chineseMeanings": [{"pos": "助词", "meanings": ["提示主题"]}],
        "chineseSummary": "助词 提示主题",
    }
    cached_particle = svc.lookup_word("は")
    assert cached_particle is not None
    assert cached_particle.reading == "は"
    assert parse_qs(urlparse(cached_particle.audio_url).query).get("audio") == ["わ"]

    # Simulate an old cached inflected verb with an empty reading and broken audio URL.
    svc._mem_cache["ja:投げ捨てたなら"] = {
        "v": CACHE_VERSION,
        "jaRev": JA_CACHE_REVISION,
        "word": "投げ捨てたなら",
        "lemma": "投げ捨てる",
        "lang": "ja",
        "reading": "",
        "audioUs": build_youdao_ja_voice_url("投げ捨てたなら"),
        "audioUk": build_youdao_ja_voice_url("投げ捨てたなら"),
        "chineseMeanings": [{"pos": "他下一", "meanings": ["扔掉"]}],
        "chineseSummary": "他下一 扔掉",
    }
    cached_verb = svc.lookup_word("投げ捨てたなら")
    assert cached_verb is not None
    assert cached_verb.reading == "なげすてる"
    assert format_reading_with_romaji(cached_verb.reading, cached_verb.word) == "なげすてる (nagesuteru)"
    assert parse_qs(urlparse(cached_verb.audio_url).query).get("audio") == ["投げ捨てる"]


def test_japanese_old_cache_and_candidate_order_pick_correct_headword(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    # Screenshot regression: stale cache had lemma 聞こう / reading きく for 聞こえない.
    svc._persisted_cache["ja:聞こえない"] = {
        "v": CACHE_VERSION,
        "word": "聞こえない",
        "lemma": "聞こう",
        "lang": "ja",
        "reading": "きく",
        "phoneticUs": "きく",
        "phoneticUk": "きく",
        "audioUs": build_youdao_ja_voice_url("きく"),
        "audioUk": build_youdao_ja_voice_url("きく"),
        "chineseMeanings": [{"pos": "", "meanings": ["有效，起作用"]}],
        "chineseSummary": "有效，起作用",
    }

    def fake_fetch(url: str):
        if "jsonapi" in url and "le=jap" in url:
            q = parse_qs(urlparse(url).query).get("q", [""])[0]
            if q == "聞こえない":
                return {"blng_sents_part": {"sentence-pair": []}}
            if q == "聞こう":
                return {
                    "jc": {
                        "word": [
                            {
                                "origin": "聞こう",
                                "return-phrase": {"l": {"i": "き・く"}},
                                "trs": [{"pos": "", "tr": [{"l": {"i": ["有效，起作用"]}}]}],
                            }
                        ]
                    }
                }
        if "suggest" in url:
            q = parse_qs(urlparse(url).query).get("q", [""])[0]
            if q == "聞こえる":
                return {
                    "data": {
                        "entries": [
                            {"entry": "聞こえる", "show": "聞こえる | きこえる", "explain": "【自动词・一段】听得见，听得到"}
                        ]
                    }
                }
        return None

    monkeypatch.setattr(svc, "_fetch_json", fake_fetch)
    entry = svc.lookup_word("聞こえない")
    assert entry is not None
    assert entry.lemma == "聞こえる"
    assert entry.reading == "きこえる"
    assert "听得见" in entry.chinese_summary
    assert format_reading_with_romaji(entry.reading, entry.word) == "きこえる (kikoeru)"
    assert svc._persisted_cache["ja:聞こえない"].get("jaRev") == JA_CACHE_REVISION


def test_japanese_phrase_lookup(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(
        svc,
        "_fetch_youdao_ja",
        lambda word: {
            "word": word,
            "reading": "",
            "chinese_meanings": [MeaningGroup("短语", ["学习"])],
            "examples": [ExampleSentence("日本語を勉強しています。", "日本語を勉強しています。", "我正在学日语。")],
            "origin_matched": True,
        },
    )
    monkeypatch.setattr(
        svc,
        "_fetch_google_dict",
        lambda *_a, **_k: {"translation": "正在学习", "chinese_meanings": [], "examples": []},
    )
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda *_a: "")

    entry = svc.lookup_phrase("勉強しています")
    assert entry is not None
    assert entry.lang == "ja"
    assert entry.is_phrase is True
    assert entry.source == "ja-phrase"
    assert entry.word_count >= 2
    assert "正在学习" in entry.chinese_summary
    assert entry.word == "勉強しています"
    assert entry.examples and "勉強" in entry.examples[0].en

    cached = svc.lookup_phrase("勉強しています")
    assert cached is not None and cached.source == "cache" and cached.lang == "ja"


def test_japanese_line_translation_uses_ja_source(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    posted: dict[str, object] = {}

    class Resp:
        status_code = 200

        @staticmethod
        def json():
            return [{"translations": [{"text": "你好"}]}]

    class Client:
        @staticmethod
        def post(url, json=None, headers=None):
            posted["url"] = url
            posted["json"] = json
            return Resp()

    monkeypatch.setattr(svc, "_client", Client())
    assert svc._translate_microsoft_lang(["こんにちは"], "ja") == ["你好"]
    assert "from=ja" in str(posted["url"])
    assert "to=zh-Hans" in str(posted["url"])
    assert posted["json"] == ["こんにちは"]

    monkeypatch.setattr(
        svc,
        "_translate_microsoft_lang",
        lambda texts, lang="ja", respect_cooldown=True: ["你好呀"],
    )
    assert svc.translate_line("こんにちは", lang="ja") == "你好呀"
    # Japanese translations are cached under a language-qualified key.
    assert svc.translate_line("こんにちは", lang="ja") == "你好呀"


def test_japanese_google_and_mymemory_urls(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    urls: list[str] = []

    def fake_fetch(url: str):
        urls.append(url)
        if "mymemory" in url:
            return {"responseData": {"translatedText": "早上好"}}
        return None

    monkeypatch.setattr(svc, "_fetch_json", fake_fetch)
    assert svc._fetch_mymemory("おはよう", "ja") == "早上好"
    assert "langpair=ja|zh-CN" in urls[-1]

    urls.clear()
    monkeypatch.setattr(svc, "_fetch_google_dict", lambda *_a, **_k: None)
    svc._fetch_google_web("おはよう", "ja")
    assert urls and "sl=ja" in urls[0] and "clients5.google.com" in urls[0]


# -------------------- Subtitle search Japanese filter --------------------
def test_japanese_subtitle_search_filter_and_labels():
    items = [
        SubtitleSearchResult(provider="P", title="Movie.Japanese.srt", language="Japanese"),
        SubtitleSearchResult(provider="P", title="Movie.English.srt", language="English"),
        SubtitleSearchResult(provider="P", title="Movie.中英双语.ass", language="中文/双语"),
    ]
    ja_res = SubtitleSearcher._filter_by_language(items, "ja")
    assert [it.language for it in ja_res] == ["Japanese"]
    assert _assrt_web_language_label("Movie.日语.ass") == "日语"
    assert _assrt_web_language_label("Movie.English.srt") == "英文"


def test_settings_learning_language_roundtrip(tmp_path):
    store = LocalStore(data_dir=tmp_path)
    settings = AppSettings(
        learning_language="ja",
        whisper_language="ja",
        whisper_model="medium",
        whisper_device="cpu",
    )
    store.save_settings(settings)
    loaded = store.load_settings()
    assert loaded.learning_language == "ja"
    assert loaded.whisper_language == "ja"
    assert loaded.whisper_model == "medium"
    assert loaded.whisper_device == "cpu"
    assert AppSettings.from_dict({"learning_language": "bogus"}).learning_language == "auto"
    assert AppSettings.from_dict({"whisper_language": "bogus"}).whisper_language == "auto"


# -------------------- Subtitle generation (faster-whisper wrapper) --------------------
class _FakeSeg:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    def __init__(self, language: str, duration: float) -> None:
        self.language = language
        self.duration = duration


class _FakeModel:
    def __init__(self, segments, info) -> None:
        self._segments = segments
        self._info = info
        self.kwargs: dict | None = None

    def transcribe(self, path: str, **kwargs):
        self.kwargs = kwargs
        return iter(self._segments), self._info


def test_segments_to_cues_cleans_and_trims_overlaps():
    cues = segments_to_cues(
        [
            {"start": 0.0, "end": 0.4, "text": "  こんにちは  "},
            {"start": 0.5, "end": 1.5, "text": "世界"},
            {"start": 1.2, "end": 2.0, "text": "重なり"},
            {"start": 2.0, "end": 2.1, "text": "   "},
        ]
    )
    assert [c.text for c in cues] == ["こんにちは", "世界", "重なり"]
    assert cues[0].end_ms == 400
    assert cues[1].start_ms == 500
    assert cues[1].end_ms < 1200  # overlap with the third cue was trimmed


def test_segments_to_cues_drops_silence_hallucinations_and_caps_stretched_spans(tmp_path):
    cues = segments_to_cues(
        [
            {"start": 10.0, "end": 70.0, "text": "短い歌詞", "no_speech_prob": 0.05},
            {"start": 70.0, "end": 80.0, "text": "ご視聴ありがとうございました", "no_speech_prob": 0.9},
            {"start": 70.0, "end": 76.0, "text": "次の歌詞", "no_speech_prob": 0.2},
        ]
    )
    assert [c.text for c in cues] == ["短い歌詞", "次の歌詞"]
    # A 60-second span on a tiny line is clamped to a plausible display duration.
    assert cues[0].end_ms - cues[0].start_ms <= 12_000
    assert cues[1].end_ms == 76_000


def test_segments_to_cues_keeps_high_no_speech_real_lines():
    # Singing/dialogue over loud BGM often gets no_speech_prob > 0.8; only stock
    # hallucinations should be dropped, not real lines.
    cues = segments_to_cues(
        [
            {"start": 1.0, "end": 4.0, "text": "誰もいない", "no_speech_prob": 0.82},
            {"start": 5.0, "end": 8.0, "text": "チョコレート", "no_speech_prob": 0.9},
            {"start": 9.0, "end": 12.0, "text": "ご視聴ありがとうございました", "no_speech_prob": 0.9},
        ]
    )
    assert [c.text for c in cues] == ["誰もいない", "チョコレート"]


def test_segments_to_cues_drops_stretched_goodnight_hallucination_only():
    # Whisper large-v3 hallucinates "おやすみなさい" over silent/noisy 30s windows in
    # adult audio.  A genuine short "おやすみなさい" must be kept.
    cues = segments_to_cues(
        [
            {"start": 100.0, "end": 130.0, "text": "おやすみなさい", "no_speech_prob": 0.35},
            {"start": 160.0, "end": 190.0, "text": "おすすめの動画をご覧ください", "no_speech_prob": 0.4},
            {"start": 200.0, "end": 202.0, "text": "おやすみなさい", "no_speech_prob": 0.2},
        ]
    )
    assert [c.text for c in cues] == ["おやすみなさい"]
    assert cues[0].start_ms == 200_000 and cues[0].end_ms == 202_000


def test_load_whisper_srt_clamps_stretched_cues(tmp_path):
    stretched = tmp_path / "Show.whisper.ja.srt"
    stretched.write_text(
        "1\n00:00:10,000 --> 00:10:00,000\n短いです\n\n"
        "2\n00:10:00,000 --> 00:10:05,000\n次の文です\n",
        encoding="utf-8",
    )
    cues = load_subtitle_file(stretched)
    assert cues[0].start_ms == 10_000
    assert cues[0].end_ms < 40_000
    assert cues[1].end_ms == 605_000

    # Non-Whisper subtitle files keep their authored durations unchanged.
    normal = tmp_path / "movie.srt"
    normal.write_text("1\n00:00:10,000 --> 00:10:00,000\nLong scene text\n", encoding="utf-8")
    assert load_subtitle_file(normal)[0].end_ms == 600_000


def test_generate_subtitles_for_video_auto_japanese(tmp_path):
    video = tmp_path / "anime.mkv"
    video.write_bytes(b"0")
    fake = _FakeModel(
        [_FakeSeg(0.0, 1.2, "こんにちは"), _FakeSeg(4.0, 5.0, "さようなら")],
        _FakeInfo("ja", 10.0),
    )
    progress: list[float] = []
    statuses: list[str] = []
    result = generate_subtitles_for_video(
        video,
        language="auto",
        model_size="tiny",
        model=fake,
        progress_callback=lambda f, _t, _d: progress.append(f),
        status_callback=statuses.append,
    )
    assert result.language == "ja"
    assert fake.kwargs and fake.kwargs.get("vad_filter") is False
    assert fake.kwargs.get("no_speech_threshold") == 0.95
    assert "language" not in fake.kwargs
    assert result.output_path == tmp_path / "anime.whisper.ja.srt"
    assert result.output_path.is_file()
    assert progress and progress[-1] == 1.0
    reloaded = load_subtitle_file(result.output_path)
    assert [c.text for c in reloaded] == ["こんにちは", "さようなら"]
    assert reloaded[0].start_ms == 0 and reloaded[1].start_ms == 4000


def test_generate_subtitles_explicit_english_and_unsupported_detection(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0")

    fake_en = _FakeModel([_FakeSeg(0.0, 1.0, "Hello there")], _FakeInfo("ja", 2.0))
    result = transcribe_video(video, language="en", model_size="tiny", model=fake_en)
    assert result.language == "en"
    assert fake_en.kwargs and fake_en.kwargs.get("language") == "en"
    assert result.cues[0].text == "Hello there"

    fake_fr = _FakeModel([_FakeSeg(0.0, 1.0, "Bonjour")], _FakeInfo("fr", 2.0))
    with pytest.raises(SubtitleGenerationError, match="仅支持"):
        transcribe_video(video, language="auto", model_size="tiny", model=fake_fr)

    fake_empty = _FakeModel([], _FakeInfo("en", 2.0))
    with pytest.raises(SubtitleGenerationError, match="未识别"):
        transcribe_video(video, language="auto", model_size="tiny", model=fake_empty)


def test_transcribe_video_retries_shifted_window_for_hallucination(tmp_path, monkeypatch):
    """A 30s hallucination window is retried with shifted 30s slices to recover lyrics."""
    video = tmp_path / "concert.avi"
    video.write_bytes(b"0")

    class RetryModel:
        def __init__(self):
            self.calls = []

        def transcribe(self, source, **kwargs):
            initial = isinstance(source, str)
            self.calls.append(initial)
            if initial:
                return iter(
                    [
                        _FakeSeg(5.0, 35.0, "作詞・作曲・編曲 初音ミク"),
                        _FakeSeg(35.42, 40.42, "君は僕の味方"),
                    ]
                ), _FakeInfo("ja", 50.0)
            # Every shifted clip returns the real lyric relative to the clip start.
            return iter([_FakeSeg(0.0, 13.3, "いつだって一緒だった")]), _FakeInfo("ja", 30.0)

    monkeypatch.setattr(gen, "_decode_audio_for_retry", lambda _vp: [0.0] * (50 * 16000))
    model = RetryModel()
    result = transcribe_video(video, language="ja", model_size="tiny", model=model)
    assert model.calls[0] is True and len(model.calls) > 1
    texts = [c.text for c in result.cues]
    assert "作詞・作曲・編曲 初音ミク" not in texts
    assert "いつだって一緒だった" in texts
    assert "君は僕の味方" in texts
    recovered = next(c for c in result.cues if c.text == "いつだって一緒だった")
    assert recovered.start_ms >= 5000 and recovered.end_ms <= 35000


def test_transcribe_video_retries_long_hallucination_group_across_whole_span(tmp_path, monkeypatch):
    """A 90s hallucinated intro must also be retried near its end, not only its start."""
    from array import array

    video = tmp_path / "concert.mkv"
    video.write_bytes(b"0")

    class LongIntroModel:
        def __init__(self) -> None:
            self.window_starts: list[int] = []

        def transcribe(self, source, **kwargs):
            if isinstance(source, str):
                return iter(
                    [
                        _FakeSeg(0.0, 30.0, "ご視聴ありがとうございました"),
                        _FakeSeg(30.0, 60.0, "ご視聴ありがとうございました"),
                        _FakeSeg(60.0, 90.0, "作詞・作曲・編曲 初音ミク"),
                        _FakeSeg(90.0, 101.0, "できると思った 一人でやれると思った"),
                    ]
                ), _FakeInfo("ja", 130.0)
            # Fake audio stores its absolute second in each sample so the model
            # can tell which retry window it is transcribing.
            window_start = int(float(source[0]))
            self.window_starts.append(window_start)
            if 70 <= window_start <= 85:
                return iter(
                    [
                        _FakeSeg(
                            80.0 - window_start,
                            87.0 - window_start,
                            "傷ついた心 引きずり歩いてた",
                        ),
                        # Fragment of the next real cue; must not create a
                        # duplicate next to the existing full line.
                        _FakeSeg(
                            88.0 - window_start,
                            92.0 - window_start,
                            "できると思った",
                        ),
                    ]
                ), _FakeInfo("ja", 30.0)
            return iter(
                [_FakeSeg(0.0, 30.0, "ご視聴ありがとうございました")]
            ), _FakeInfo("ja", 30.0)

    audio = array("f", (float(i // 16000) for i in range(130 * 16000)))
    monkeypatch.setattr(gen, "_decode_audio_for_retry", lambda _vp: audio)
    model = LongIntroModel()
    result = transcribe_video(video, language="ja", model_size="tiny", model=model)
    assert [c.text for c in result.cues] == [
        "傷ついた心 引きずり歩いてた",
        "できると思った 一人でやれると思った",
    ]
    assert any(start >= 70 for start in model.window_starts)
    first = result.cues[0]
    assert first.start_ms == 80_000 and first.end_ms == 87_000


def test_transcribe_video_drops_unrecovered_stock_hallucination(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0")

    class NoRecoveryModel:
        def transcribe(self, source, **kwargs):
            if isinstance(source, str):
                return iter(
                    [
                        _FakeSeg(0.0, 22.0, "作詞・作曲・編曲 初音ミク"),
                        _FakeSeg(22.0, 30.0, "忘れない 君と過ごした日々"),
                    ]
                ), _FakeInfo("ja", 40.0)
            return iter([]), _FakeInfo("ja", 30.0)

    monkeypatch.setattr(gen, "_decode_audio_for_retry", lambda _vp: [0.0] * (40 * 16000))
    result = transcribe_video(
        video, language="ja", model_size="tiny", model=NoRecoveryModel()
    )
    assert [c.text for c in result.cues] == ["忘れない 君と過ごした日々"]


def test_transcribe_video_does_not_accept_goodnight_hallucination_as_recovery(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0")

    class RetryHallucinationModel:
        def transcribe(self, source, **kwargs):
            if isinstance(source, str):
                return iter(
                    [
                        _FakeSeg(0.0, 22.0, "作詞・作曲・編曲 初音ミク"),
                        _FakeSeg(30.0, 33.0, "本当の台詞"),
                    ]
                ), _FakeInfo("ja", 40.0)
            # Shifted retries of the silent span hallucinate a full-window goodnight.
            return iter([_FakeSeg(0.0, 30.0, "おやすみなさい")]), _FakeInfo("ja", 30.0)

    monkeypatch.setattr(gen, "_decode_audio_for_retry", lambda _vp: [0.0] * (40 * 16000))
    result = transcribe_video(
        video, language="ja", model_size="tiny", model=RetryHallucinationModel()
    )
    assert [c.text for c in result.cues] == ["本当の台詞"]


def test_generation_cancel_and_missing_video(tmp_path):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0")
    cancel = threading.Event()
    cancel.set()
    fake = _FakeModel([_FakeSeg(0.0, 1.0, "Hello")], _FakeInfo("en", 1.0))
    with pytest.raises(SubtitleGenerationCancelled):
        transcribe_video(video, language="en", cancel_event=cancel, model=fake)
    with pytest.raises(SubtitleGenerationError, match="找不到视频"):
        transcribe_video(tmp_path / "missing.mp4", language="en", model_size="tiny", model=fake)

    with pytest.raises(SubtitleGenerationError, match="不支持"):
        transcribe_video(video, language="fr", model_size="tiny", model=fake)


def test_generation_model_loader_falls_back_from_cuda_to_cpu(monkeypatch):
    attempts: list[tuple[str, str]] = []

    class FakeWhisperModel:
        def __init__(self, model_size, device, compute_type):
            attempts.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("cublas64_12.dll not found")

    monkeypatch.setattr(gen, "_require_faster_whisper", lambda: FakeWhisperModel)
    monkeypatch.setattr(gen, "_cuda_device_count", lambda: 1)
    monkeypatch.setattr(gen, "_CUDA_RUNTIME_FAILED", False)
    model, device = load_whisper_model("tiny", "auto")
    assert device == "cpu"
    assert attempts == [("cuda", "float16"), ("cpu", "int8")]
    assert isinstance(model, FakeWhisperModel)

    # Once CUDA failed at runtime in this session, auto goes straight to CPU.
    attempts.clear()
    monkeypatch.setattr(gen, "_CUDA_RUNTIME_FAILED", True)
    model2, device2 = load_whisper_model("tiny", "auto")
    assert device2 == "cpu"
    assert attempts == [("cpu", "int8")]
    assert isinstance(model2, FakeWhisperModel)


def test_cuda_runtime_missing_cublas_falls_back_to_cpu(tmp_path, monkeypatch):
    """faster-whisper fails lazily on first transcribe with a missing cuBLAS DLL error."""
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"0")

    class CudaModel:
        def transcribe(self, path, **kwargs):
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

    class CpuModel:
        def transcribe(self, path, **kwargs):
            return iter([_FakeSeg(0.0, 1.0, "Hello after fallback")]), _FakeInfo("en", 2.0)

    loads: list[str] = []

    def fake_load(model_size, device):
        loads.append(device)
        if device in ("auto", "cuda"):
            return CudaModel(), "cuda"
        return CpuModel(), "cpu"

    monkeypatch.setattr(gen, "load_whisper_model", fake_load)
    monkeypatch.setattr(gen, "_CUDA_RUNTIME_FAILED", False)
    statuses: list[str] = []
    result = transcribe_video(
        video,
        language="auto",
        model_size="tiny",
        device="auto",
        status_callback=statuses.append,
    )
    assert loads == ["auto", "cpu"]
    assert result.device == "cpu"
    assert result.language == "en"
    assert result.cues and result.cues[0].text == "Hello after fallback"
    assert any("CPU" in s for s in statuses)
    assert gen._CUDA_RUNTIME_FAILED is True


# -------------------- GUI integration --------------------
def _make_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    return app


def test_gui_japanese_subtitles_overlay_tooltip_and_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _make_app()
    from local_language_reactor.ui.main_window import MainWindow

    srt = tmp_path / "ja.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n私は学生です。\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\n日本語を勉強しています。\n",
        encoding="utf-8",
    )
    win = MainWindow()
    win.resize(1280, 720)
    win.show()
    app.processEvents()
    try:
        win.load_external_subtitle(srt)
        assert win._cues and win._subtitle_lang == "ja"
        assert win._tracks[-1].language == "ja"
        win._on_video_position(1500)
        app.processEvents()
        overlay = win._overlay
        assert overlay.isVisible()
        display_words = [w.display_word for w in overlay._word_widgets]
        assert "私" in display_words and "学生" in display_words

        # Selecting two adjacent Japanese words joins them without inserting a space.
        # Keep the UI phrase callback offline so the test never hits a dictionary server.
        monkeypatch.setattr(
            win.dict_service,
            "lookup_phrase",
            lambda text, accent="us": WordEntry(
                word=text,
                chinese_meanings=[MeaningGroup("释义", ["测试短语"])],
                chinese_summary="释义 测试短语",
                source="ja-phrase",
                is_phrase=True,
                word_count=2,
                lang="ja",
            ),
        )
        captured: list[str] = []
        overlay.phrase_selected.connect(lambda phrase, _ctx, _rect: captured.append(phrase))
        overlay._start_phrase_selection(0)
        overlay._update_phrase_selection(1)
        overlay._finish_phrase_selection(None)
        assert captured == ["私は"]

        # Tooltip shows Japanese reading / accent tag and resolves grammar particles locally.
        spoken: list[str] = []
        monkeypatch.setattr(win, "_pronounce_text", lambda text, audio_url="": spoken.append(text))
        from PySide6.QtCore import QPoint, QRect

        anchor = QRect(win.mapToGlobal(QPoint(200, 560)), overlay.size())
        win._on_word_clicked("は", "は", "私は学生です。", anchor)
        deadline = time.time() + 2
        while win._tooltip.current_entry() is None and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert win._tooltip.current_entry() is not None
        assert win._tooltip.current_entry().lang == "ja"
        assert "主题" in win._tooltip.current_entry().chinese_summary
        assert win._tooltip._speak_btn.text().startswith("🔊 日")

        # Japanese readings display romaji next to the kana in the dictionary card.
        from local_language_reactor.ui.tooltip import DictionaryTooltip

        tip = DictionaryTooltip()
        tip.set_entry(
            WordEntry(
                word="食べる",
                lang="ja",
                reading="たべる",
                phonetic="たべる",
                chinese_meanings=[MeaningGroup("動詞", ["吃"])],
                chinese_summary="動詞 吃",
                source="ja",
            ),
            "食べる",
            "us",
            False,
        )
        assert tip._speak_btn.text() == "🔊 日  たべる (taberu)"
        tip.deleteLater()

        # Vocabulary book shows the same kana + romaji pronunciation.
        win.vocab_list = [
            {
                "word": "食べる",
                "phonetic": "たべる",
                "chineseSummary": "動詞 吃",
                "context": "",
            }
        ]
        win.open_settings_dialog(1)
        assert win._settings_dialog is not None
        win._settings_dialog.refresh_vocab()
        assert win._settings_dialog._vocab_table.item(0, 1).text() == "たべる (taberu)"
        win._settings_dialog.close()

        # Learning language setting exists and toggling it updates the window.
        win.open_settings_dialog(0)
        assert win._settings_dialog._combo_learning_lang.findData("ja") >= 0
        win._settings_dialog._set_combo_data(win._settings_dialog._combo_learning_lang, "ja")
        win._settings_dialog._emit_settings()
        app.processEvents()
        assert win.settings.learning_language == "ja"
        win._settings_dialog.close()
    finally:
        win.close()
        app.processEvents()


def test_gui_subtitle_studio_has_generation_tab_and_loads_generated_track(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _make_app()
    from local_language_reactor.ui.main_window import MainWindow

    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        win.open_subtitle_studio(3)
        dlg = win._sub_dialog
        assert dlg is not None
        assert dlg._tabs.count() == 5
        assert dlg._tabs.currentIndex() == 3
        assert dlg._tabs.tabText(4).startswith("🎵")
        assert dlg._gen_lang_combo.findData("ja") >= 0
        assert dlg._gen_lang_combo.findData("en") >= 0
        assert dlg._gen_lang_combo.findData("auto") >= 0
        assert dlg._gen_model_combo.findData("small") >= 0
        dlg.close()

        generated = tmp_path / "movie.whisper.ja.srt"
        generated.write_text(
            "1\n00:00:00,000 --> 00:00:01,120\nこんにちは\n",
            encoding="utf-8",
        )
        win._on_generated_subtitle_ready(str(generated), "ja")
        app.processEvents()
        assert win._tracks and win._tracks[-1].language == "ja"
        assert win._tracks[-1].source == "generated"
        assert win._tracks[-1].title.startswith("Whisper ·")
        assert win._subtitle_lang == "ja"
    finally:
        win.close()
        app.processEvents()


def test_generation_language_choice_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _make_app()
    from local_language_reactor.ui.main_window import MainWindow

    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        win.open_subtitle_studio(3)
        dlg = win._sub_dialog
        dlg._gen_lang_combo.setCurrentIndex(dlg._gen_lang_combo.findData("ja"))
        app.processEvents()
        assert win.settings.whisper_language == "ja"
        assert win.store.load_settings().whisper_language == "ja"

        dlg.close()
        win._sub_dialog = None
        win.open_subtitle_studio(3)
        reopened = win._sub_dialog
        assert reopened is not None
        assert reopened._gen_lang_combo.currentData() == "ja"
        reopened.close()
    finally:
        win.close()
        app.processEvents()


def test_subtitle_search_language_choice_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _make_app()
    from local_language_reactor.config import AppSettings
    from local_language_reactor.ui.subtitle_dialog import SubtitleStudioDialog
    from local_language_reactor.ui.main_window import MainWindow

    assert AppSettings.from_dict({"subtitle_search_language": "bogus"}).subtitle_search_language == "all"
    assert AppSettings.from_dict({"subtitle_search_language": "bilingual"}).subtitle_search_language == "bilingual"

    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        win.open_subtitle_studio(0)
        dlg = win._sub_dialog
        dlg._lang_combo.setCurrentIndex(dlg._lang_combo.findData("bilingual"))
        app.processEvents()
        assert dlg._search_lang == "bilingual"
        assert win.settings.subtitle_search_language == "bilingual"
        assert win.store.load_settings().subtitle_search_language == "bilingual"
        assert not dlg._res_table.isColumnHidden(5)

        dlg.close()
        win._sub_dialog = None
        win.open_subtitle_studio(0)
        reopened = win._sub_dialog
        assert reopened is not None
        assert reopened._lang_combo.currentData() == "bilingual"
        assert reopened._search_lang == "bilingual"
        assert reopened._search_status_lbl.text() == SubtitleStudioDialog.BILINGUAL_HINT
        reopened.close()
    finally:
        win.close()
        app.processEvents()


def test_subtitle_generation_keeps_running_after_dialog_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _make_app()
    from local_language_reactor.subtitles.generator import GenerationResult
    from local_language_reactor.ui import subtitle_dialog as dialog_mod
    from local_language_reactor.ui.main_window import MainWindow

    video = tmp_path / "demo.mp4"
    video.write_bytes(b"0")
    out_srt = tmp_path / "demo.whisper.ja.srt"
    first_progress = threading.Event()
    release = threading.Event()

    def fake_generate(vp, language="auto", model_size="small", device="auto", output_dir=None,
                      progress_callback=None, status_callback=None, cancel_event=None, model=None,
                      **kwargs):
        if status_callback:
            status_callback("正在识别语音...")
        if progress_callback:
            progress_callback(0.42, "こんにちは", 4000)
        first_progress.set()
        while not release.wait(0.01):
            if cancel_event is not None and cancel_event.is_set():
                raise SubtitleGenerationCancelled("已取消")
        out_srt.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n", encoding="utf-8"
        )
        if progress_callback:
            progress_callback(1.0, "こんにちは", 1000)
        return GenerationResult(cues=[], language="ja", duration_ms=1000, output_path=out_srt)

    monkeypatch.setattr(dialog_mod, "generate_subtitles_for_video", fake_generate)

    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        win._video_path = str(video)
        win.open_subtitle_studio(3)
        dlg = win._sub_dialog
        dlg._gen_lang_combo.setCurrentIndex(dlg._gen_lang_combo.findData("ja"))
        dlg._start_generation()
        assert first_progress.wait(2)
        deadline = time.time() + 2
        while dlg._gen_progress_bar.value() != 42 and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert dlg._gen_progress_bar.value() == 42
        assert "正在识别语音" in dlg._gen_status_lbl.text()
        cancel_event = dlg._gen_cancel_event

        dlg.close()
        app.processEvents()
        assert not dlg.isVisible()
        assert dlg._gen_running
        assert cancel_event is not None and not cancel_event.is_set()

        # Reopening while the job is still running shows the same live progress.
        win.open_subtitle_studio(3)
        app.processEvents()
        assert win._sub_dialog is dlg
        assert dlg.isVisible()
        assert dlg._gen_progress_bar.value() == 42
        assert dlg._gen_cancel_event is cancel_event

        # Close again and let the background task finish while hidden.
        dlg.close()
        app.processEvents()
        release.set()
        deadline = time.time() + 3
        while dlg._gen_running and time.time() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert not dlg._gen_running
        assert out_srt.is_file()
        assert win._tracks and win._tracks[-1].source == "generated"

        win.open_subtitle_studio(3)
        app.processEvents()
        assert dlg.isVisible()
        assert dlg._gen_progress_bar.value() == 100
        assert "已生成" in dlg._gen_status_lbl.text()
    finally:
        release.set()
        win.close()
        app.processEvents()


def test_dialog_generation_worker_updates_progress_and_emits_path(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _make_app()
    from local_language_reactor.config import AppSettings
    from local_language_reactor.subtitles.generator import GenerationResult
    from local_language_reactor.ui import subtitle_dialog as dialog_mod
    from local_language_reactor.ui.subtitle_dialog import SubtitleStudioDialog

    video = tmp_path / "demo.mp4"
    video.write_bytes(b"0")
    out_srt = tmp_path / "demo.whisper.ja.srt"

    def fake_generate(vp, language="auto", model_size="small", device="auto", output_dir=None,
                      progress_callback=None, status_callback=None, cancel_event=None, model=None):
        if status_callback:
            status_callback("正在识别语音...")
        if progress_callback:
            progress_callback(0.5, "こんにちは", 4000)
        out_srt.write_text(
            "1\n00:00:00,000 --> 00:00:01,000\nこんにちは\n", encoding="utf-8"
        )
        return GenerationResult(cues=[], language="ja", duration_ms=1000, output_path=out_srt)

    monkeypatch.setattr(dialog_mod, "generate_subtitles_for_video", fake_generate)

    dlg = SubtitleStudioDialog(
        settings=AppSettings(),
        download_fallback_dir=tmp_path,
        get_video_path=lambda: str(video),
        get_video_time_ms=lambda: 0,
        get_tracks=lambda: ([], -1),
        get_cues=lambda: ([], []),
        initial_tab=3,
    )
    ready: list[tuple[str, str]] = []
    dlg.generated_subtitle_ready.connect(lambda path, lang: ready.append((path, lang)))
    dlg._gen_lang_combo.setCurrentIndex(dlg._gen_lang_combo.findData("ja"))
    dlg._start_generation()

    deadline = time.time() + 3
    while (dlg._gen_running or not ready) and time.time() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not dlg._gen_running
    assert ready == [(str(out_srt), "ja")]
    assert dlg._gen_progress_bar.value() == 100
    assert "已生成" in dlg._gen_status_lbl.text()
    assert dlg._settings.whisper_model == "small"
    dlg.close()
    app.processEvents()
    time.sleep(0.03)
    app.processEvents()

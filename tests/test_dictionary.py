"""Tests for DictionaryService offline fallback and caching."""

import time

from local_language_reactor.config import LocalStore
from local_language_reactor.dictionary.service import (
    GOOGLE_WEB_URL,
    DictionaryService,
    ExampleSentence,
    MeaningGroup,
    build_youdao_voice_url,
)


def test_dictionary_offline_mini_dict_and_cache(tmp_path, monkeypatch):
    store = LocalStore(data_dir=tmp_path)
    svc = DictionaryService(store)

    # Disable network calls to test deterministic offline fallback + lemma resolution
    monkeypatch.setattr(svc, "_fetch_json", lambda _url: None)

    entry_exact = svc.lookup_word("hello", accent="us")
    assert entry_exact is not None
    assert entry_exact.phonetic_us == "/həˈloʊ/"
    assert entry_exact.phonetic_uk == "/həˈləʊ/"
    assert "你好" in entry_exact.chinese_summary
    assert entry_exact.source == "local"

    entry_contraction = svc.lookup_word("can't", accent="uk")
    assert entry_contraction is not None
    assert entry_contraction.contraction_note == "cannot"
    assert entry_contraction.phonetic == "/kɑːnt/"

    # Inflected word resolving to mini_dict lemma
    entry_lemma = svc.lookup_word("remembered", accent="us")
    assert entry_lemma is not None
    assert entry_lemma.lemma == "remember"
    assert "记得" in entry_lemma.chinese_summary

    # Verify cache hit
    cached = svc.lookup_word("hello", accent="uk")
    assert cached is not None
    assert cached.source == "cache"
    assert cached.phonetic == "/həˈləʊ/"


def test_line_translation_does_not_retry_failing_line(tmp_path, monkeypatch):
    """字幕每帧都会请求同一句，失败时必须退避，不能每帧重发一次网络请求。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    calls = {"n": 0}

    def fake_google(_text):
        calls["n"] += 1
        return ""

    monkeypatch.setattr(svc, "_translate_microsoft", lambda _texts, respect_cooldown=True: [])
    monkeypatch.setattr(svc, "_fetch_google_web", fake_google)
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _text: "")

    for _ in range(120):
        assert svc.translate_line("A line that cannot be translated.") == ""

    assert calls["n"] == 1


def test_line_translation_caches_and_dedupes(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    calls = {"n": 0}

    def fake_google(_text):
        calls["n"] += 1
        return "你好，世界。"

    monkeypatch.setattr(svc, "_translate_microsoft", lambda _texts, respect_cooldown=True: [])
    monkeypatch.setattr(svc, "_fetch_google_web", fake_google)

    for _ in range(60):
        assert svc.translate_line("Hello, world.") == "你好，世界。"
    assert calls["n"] == 1


def test_line_translation_rejects_mymemory_quota_warning(tmp_path, monkeypatch):
    """MyMemory 配额用尽时会以 200 返回英文警告，不能被当成译文显示。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(svc, "_translate_microsoft", lambda _texts, respect_cooldown=True: [])
    monkeypatch.setattr(svc, "_fetch_google_web", lambda _t: "")

    warning = "MYMEMORY WARNING: YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY."
    monkeypatch.setattr(
        svc,
        "_fetch_json",
        lambda _url: {"responseData": {"translatedText": warning}},
    )

    assert svc.translate_line("Some English line.") == ""
    # 触发配额后应进入冷却，不再继续打 MyMemory
    assert svc._mymemory_cooldown_until > 0


def test_line_translation_drops_non_chinese_output(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(svc, "_translate_microsoft", lambda _texts, respect_cooldown=True: [])
    monkeypatch.setattr(svc, "_fetch_google_web", lambda _t: "John Smith")
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _t: "")

    assert svc.translate_line("John Smith") == ""


def test_line_translation_uses_microsoft_batch_first(tmp_path, monkeypatch):
    """微软端点一次 POST 就能返回整组句子，不应再逐句打 Google。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    calls: list[list[str]] = []

    def fake_ms(texts, respect_cooldown=True):
        calls.append(list(texts))
        return [f"译文{idx}" for idx, _ in enumerate(texts)]

    monkeypatch.setattr(svc, "_translate_microsoft", fake_ms)
    monkeypatch.setattr(
        svc,
        "_fetch_google_web",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Google should not be called")),
    )

    result = svc.translate_lines(["Hello.", "World.", "Hello."])

    assert result == {"Hello.": "译文0", "World.": "译文1"}
    assert calls == [["Hello.", "World."]]


def test_microsoft_batch_partial_failure_only_retries_missing_line(tmp_path, monkeypatch):
    """批量里只有一句拿不到中文时，只对那一句降级，其余不重复请求。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(
        svc,
        "_translate_microsoft",
        lambda texts, respect_cooldown=True: ["你好。", ""],
    )
    google_calls: list[str] = []

    def fake_google(text):
        google_calls.append(text)
        return "世界。"

    monkeypatch.setattr(svc, "_fetch_google_web", fake_google)
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _t: "")

    result = svc.translate_lines(["Hello.", "John Smith"])

    assert result == {"Hello.": "你好。", "John Smith": "世界。"}
    assert google_calls == ["John Smith"]


def test_line_translation_falls_back_to_google_when_microsoft_fails(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(svc, "_translate_microsoft", lambda _texts, respect_cooldown=True: [])
    monkeypatch.setattr(svc, "_fetch_google_web", lambda _t: "你好，世界。")
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _t: "")

    assert svc.translate_line("Hello, world.") == "你好，世界。"


def test_microsoft_provider_parses_batch_response(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    class _Resp:
        status_code = 200

        @staticmethod
        def json():
            return [
                {"translations": [{"text": "你好，世界。"}]},
                {"translations": [{"text": "早上好。"}]},
            ]

    posted: dict[str, object] = {}

    class _Client:
        @staticmethod
        def post(url, json=None, headers=None):
            posted["url"] = url
            posted["json"] = json
            return _Resp()

    monkeypatch.setattr(svc, "_client", _Client())

    out = svc._translate_microsoft(["Hello world.", "Good morning."])

    assert out == ["你好，世界。", "早上好。"]
    assert "edge.microsoft.com/translate/translatetext" in str(posted["url"])
    assert "to=zh-Hans" in str(posted["url"])
    assert posted["json"] == ["Hello world.", "Good morning."]


def test_microsoft_provider_cools_down_after_rate_limit(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    calls = {"n": 0}

    class _Resp:
        status_code = 429

        @staticmethod
        def json():
            return []

    class _Client:
        @staticmethod
        def post(url, json=None, headers=None):
            calls["n"] += 1
            return _Resp()

    monkeypatch.setattr(svc, "_client", _Client())

    assert svc._translate_microsoft(["Hello."]) == []
    assert svc._edge_cooldown_until > 0
    assert svc._translate_microsoft(["Hello again."]) == []
    assert calls["n"] == 1


def test_google_web_falls_back_to_clients5_host(tmp_path, monkeypatch):
    """translate.googleapis.com 被 429 时，Chrome 扩展主机仍需能拿到译文。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(svc, "_fetch_google_dict", lambda _t, is_single_word=True: None)
    urls: list[str] = []

    def fake_fetch(url):
        urls.append(url)
        return ["你好，世界。"] if "clients5.google.com" in url else None

    monkeypatch.setattr(svc, "_fetch_json", fake_fetch)

    assert svc._fetch_google_web("Hello, world.") == "你好，世界。"
    assert urls and "clients5.google.com" in urls[0]


def test_google5_host_rate_limit_enters_cooldown(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    class _Resp:
        status_code = 429

    class _Client:
        @staticmethod
        def get(_url):
            return _Resp()

    monkeypatch.setattr(svc, "_client", _Client())

    assert svc._fetch_json(GOOGLE_WEB_URL + "test") is None
    assert svc._google5_cooldown_until > 0


def test_all_providers_cooling_does_not_mark_failure(tmp_path, monkeypatch):
    """所有源都在冷却时不能把句子记成失败，否则冷却结束后还要再等 90 秒。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    until = time.monotonic() + 60
    svc._edge_cooldown_until = until
    svc._google_cooldown_until = until
    svc._google5_cooldown_until = until
    svc._mymemory_cooldown_until = until
    called: list[object] = []

    monkeypatch.setattr(
        svc,
        "_translate_microsoft",
        lambda texts, respect_cooldown=True: called.append(texts) or [],
    )

    assert svc.translate_line("Hello, world.") == ""
    assert called == []
    assert "Hello, world." not in svc._line_fail_until


def test_translation_provider_preference_and_probe(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    svc.set_translation_provider("mymemory")
    assert svc.translation_provider() == "mymemory"
    assert svc._provider_order()[0] == "mymemory"

    svc.set_translation_provider("bogus")
    assert svc.translation_provider() == "auto"
    assert svc._provider_order() == ["microsoft", "google", "mymemory"]

    monkeypatch.setattr(svc, "_translate_microsoft", lambda _texts, respect_cooldown=True: ["测试译文"])
    monkeypatch.setattr(
        svc,
        "_fetch_google_web",
        lambda _t: (_ for _ in ()).throw(RuntimeError("blocked")),
    )
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _t: "")

    reports = svc.probe_translation_providers()
    assert [row["provider"] for row in reports] == ["microsoft", "google", "mymemory"]
    assert reports[0]["ok"] is True
    assert reports[1]["ok"] is False
    assert reports[2]["ok"] is False


def test_lookup_phrase_uses_web_primary_and_caches(tmp_path, monkeypatch):
    """多词拖选短语应返回短语释义、例句、词数并写入独立缓存。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))

    def fake_youdao(_word: str):
        return {
            "phonetic_us": "",
            "phonetic_uk": "",
            "chinese_meanings": [MeaningGroup("短语", ["期待：指对未来的某事充满期待。"])],
            "web_meanings": [MeaningGroup("网络", ["盼望", "期待", "预期"])],
            "examples": [
                ExampleSentence(
                    "I look forward to hearing from you.",
                    "I <b>look</b> forward to hearing from you.",
                    "盼望着收到你的信。",
                )
            ],
        }

    monkeypatch.setattr(svc, "_fetch_youdao_detail", fake_youdao)
    monkeypatch.setattr(
        svc,
        "_fetch_google_dict",
        lambda _text, is_single_word=True: {
            "translation": "期待",
            "chinese_meanings": [MeaningGroup("v.", ["期待", "期盼"])],
            "examples": [],
        },
    )
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _text: "")

    entry = svc.lookup_phrase("  “Look forward to!”  ", accent="us")
    assert entry is not None
    assert entry.is_phrase is True
    assert entry.word_count == 3
    assert entry.chinese_summary.startswith("释义 盼望")
    assert "网络" in entry.chinese_summary
    assert entry.examples
    assert entry.source == "phrase"

    cached = svc.lookup_phrase("look forward to", accent="uk")
    assert cached is not None
    assert cached.source == "cache"
    assert cached.is_phrase is True
    assert cached.word_count == 3
    assert cached.audio_url == build_youdao_voice_url(cached.word, "uk")


def test_lookup_phrase_single_word_delegates_to_word_lookup(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(svc, "_fetch_json", lambda _url: None)

    entry = svc.lookup_phrase("hello", accent="us")
    assert entry is not None
    assert entry.is_phrase is False
    assert "你好" in entry.chinese_summary
    assert svc.lookup_phrase("...", accent="us") is None

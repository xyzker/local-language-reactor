"""Tests for DictionaryService offline fallback and caching."""

from local_language_reactor.config import LocalStore
from local_language_reactor.dictionary.service import DictionaryService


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

    def fake_google(_text, is_single_word=True):
        calls["n"] += 1
        return None

    monkeypatch.setattr(svc, "_fetch_google_dict", fake_google)
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _text: "")

    for _ in range(120):
        assert svc.translate_line("A line that cannot be translated.") == ""

    assert calls["n"] == 1


def test_line_translation_caches_and_dedupes(tmp_path, monkeypatch):
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    calls = {"n": 0}

    def fake_google(_text, is_single_word=True):
        calls["n"] += 1
        return {"translation": "你好，世界。", "chinese_meanings": [], "examples": []}

    monkeypatch.setattr(svc, "_fetch_google_dict", fake_google)

    for _ in range(60):
        assert svc.translate_line("Hello, world.") == "你好，世界。"
    assert calls["n"] == 1


def test_line_translation_rejects_mymemory_quota_warning(tmp_path, monkeypatch):
    """MyMemory 配额用尽时会以 200 返回英文警告，不能被当成译文显示。"""
    svc = DictionaryService(LocalStore(data_dir=tmp_path))
    monkeypatch.setattr(svc, "_fetch_google_dict", lambda _t, is_single_word=True: None)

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
    monkeypatch.setattr(
        svc,
        "_fetch_google_dict",
        lambda _t, is_single_word=True: {"translation": "John Smith", "chinese_meanings": [], "examples": []},
    )
    monkeypatch.setattr(svc, "_fetch_mymemory", lambda _t: "")

    assert svc.translate_line("John Smith") == ""

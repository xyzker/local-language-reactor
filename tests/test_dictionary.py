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

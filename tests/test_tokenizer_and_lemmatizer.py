"""Tests for English tokenizer and lemmatizer."""

from local_language_reactor.dictionary.lemmatizer import get_word_candidates
from local_language_reactor.dictionary.tokenizer import normalize_lookup_word, tokenize_text


def test_normalize_lookup_word():
    assert normalize_lookup_word("Don’t,") == "don't"
    assert normalize_lookup_word("...state-of-the-art!") == "state-of-the-art"
    assert normalize_lookup_word("1234") == ""


def test_tokenize_text_preserves_contractions_and_hyphens():
    tokens = tokenize_text("Wait—I'm well-known, aren't I?")
    words = [t for t in tokens if t.kind == "word"]
    assert [w.normalized for w in words] == ["wait", "i'm", "well-known", "aren't", "i"]
    assert "".join(t.value for t in tokens) == "Wait—I'm well-known, aren't I?"


def test_lemmatizer_candidates():
    assert "go" in get_word_candidates("went")
    assert "child" in get_word_candidates("children")
    assert "run" in get_word_candidates("running")
    assert "carry" in get_word_candidates("carried")
    assert "will" in get_word_candidates("won't")
    assert "can" in get_word_candidates("can't")

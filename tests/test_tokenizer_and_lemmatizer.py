"""Tests for English tokenizer and lemmatizer."""

from local_language_reactor.dictionary.lemmatizer import get_word_candidates
from local_language_reactor.dictionary.tokenizer import (
    normalize_lookup_word,
    phrase_span_indices,
    phrase_span_runs,
    phrase_word_parts,
    saved_phrase_parts,
    tokenize_text,
)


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


def test_saved_phrase_parts_split_multi_word_vocab_keys():
    assert phrase_word_parts("A little bit") == ["a", "little", "bit"]
    assert phrase_word_parts("take, off!") == ["take", "off"]
    assert phrase_word_parts("opera") == ["opera"]

    parts = saved_phrase_parts({"a little bit", "long way", "opera", "take, off", "don't know"})
    assert parts[0] == ("a", "little", "bit")  # longest phrase first
    assert ("take", "off") in parts
    assert ("don't", "know") in parts
    assert all(len(phrase) >= 2 for phrase in parts)


def test_phrase_span_indices_marks_every_word_of_saved_phrase():
    words = [
        token.normalized
        for token in tokenize_text("A little bit of opera goes a long way.")
        if token.kind == "word"
    ]
    marks = phrase_span_indices(words, saved_phrase_parts({"a little bit", "long way"}))
    assert marks == {0, 1, 2, 7, 8}
    # Single-word keys stay plain set membership, not phrase spans.
    assert phrase_span_indices(words, saved_phrase_parts({"opera"})) == set()


def test_phrase_span_indices_prefers_longest_match():
    words = ["look", "forward", "to", "it"]
    phrases = saved_phrase_parts({"look forward", "look forward to"})
    assert phrase_span_indices(words, phrases) == {0, 1, 2}


def test_phrase_span_runs_keeps_each_phrase_together():
    words = ["a", "little", "bit", "of", "a", "little", "bit"]
    runs = phrase_span_runs(words, saved_phrase_parts({"a little bit"}))
    assert runs == [[0, 1, 2], [4, 5, 6]]


def test_phrase_span_indices_ignores_punctuation_between_words():
    words = [token.normalized for token in tokenize_text("Take, off!") if token.kind == "word"]
    assert words == ["take", "off"]
    assert phrase_span_indices(words, saved_phrase_parts({"take, off"})) == {0, 1}

"""Japanese subtitle language helpers: script detection, segmentation, de-inflection, and grammar glossary.

Ported from the sibling youtube-language-reactor extension (`src/shared/ja-lang.js`) so the
local player tokenizes and looks up Japanese subtitles exactly like the browser extension.

Japanese words are normally written without spaces.  Real word boundaries come from
`fugashi` (MeCab + UniDic) when it is installed; otherwise a lightweight script-run scanner is
used.  ICU/MeCab cannot de-inflect verbs, so conjugated kana tails are re-joined (`食べました`,
`使っています`, `帰らなければ`) and stripped back to the dictionary form (`食べる`) before a
dictionary lookup.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

KANJI_RE = re.compile(r"[\u3005\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
KANJI_GLOBAL_RE = re.compile(r"[\u3005\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
HIRA_RE = re.compile(r"[\u3040-\u309f]")
KATA_RE = re.compile(r"[\u30a0-\u30ff\u31f0-\u31ff]")
JA_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")

EDGE_PUNCT_RE = re.compile(
    r"^[\s、。，．,.!?！？「」『』（）()\[\]【】〈〉《》「」…‥・:：;；\"'“”‘’~〜\-—–_/\\]+"
    r"|[\s、。，．,.!?！？「」『』（）()\[\]【】〈〉《》「」…‥・:：;；\"'“”‘’~〜\-—–_/\\]+$"
)


@dataclass(slots=True)
class JaSegment:
    """One segment of Japanese text: a candidate word or plain punctuation/space.

    ``pos1``/``pos2``/``conj_form`` carry MeCab/UniDic part-of-speech metadata when
    ``fugashi`` is available.  They let :func:`segment_words` tell real conjugation
    tails (助動詞, て/ば, subsidiary verbs) apart from following nouns/particles, so
    only genuinely inflected words are re-joined.  The script-run fallback leaves
    them empty.
    """

    text: str
    word: bool
    pos1: str = ""
    pos2: str = ""
    conj_form: str = ""


def is_japanese_text(text: str) -> bool:
    """True when text is predominantly Japanese (contains kana, or mostly CJK characters)."""
    s = str(text or "").strip()
    if not s:
        return False
    if KANA_RE.search(s):
        return True
    cleaned = re.sub(r"\s+", "", s)
    ja_chars = len(JA_CHAR_RE.findall(cleaned))
    return bool(cleaned) and ja_chars / len(cleaned) > 0.5


def detect_text_language(text: str) -> str:
    """Return 'ja' for Japanese text, otherwise 'en' (the app's two learning languages)."""
    return "ja" if is_japanese_text(text) else "en"


def normalize_lang(lang: str | None) -> str:
    value = str(lang or "").strip().lower()
    if value in ("auto", ""):
        return "en"
    if value in ("ja", "jp", "jpn", "japanese", "日本語", "日"):
        return "ja"
    return "en"


def count_ja_chars(text: str) -> int:
    return len(JA_CHAR_RE.findall(str(text or "")))


def has_kanji(text: str) -> bool:
    return bool(KANJI_RE.search(str(text or "")))


def count_kanji(text: str) -> int:
    return len(KANJI_GLOBAL_RE.findall(str(text or "")))


def is_kana_only(text: str) -> bool:
    s = str(text or "")
    if not s:
        return False
    return all(bool(HIRA_RE.match(ch)) or bool(KATA_RE.match(ch)) or ch == "ー" for ch in s)


def is_hiragana_only(text: str) -> bool:
    s = str(text or "")
    if not s:
        return False
    return all(bool(HIRA_RE.match(ch)) for ch in s)


def to_hiragana(text: str) -> str:
    return re.sub(r"[\u30a1-\u30f6]", lambda m: chr(ord(m.group(0)) - 0x60), str(text or ""))


# ==================== Segmentation ====================
_tagger_checked = False
_tagger = None
_tagger_lock = threading.Lock()


def _get_tagger():
    """Return a lazily-initialised fugashi tagger when the optional package is installed."""
    global _tagger_checked, _tagger
    with _tagger_lock:
        if _tagger_checked:
            return _tagger
        _tagger_checked = True
        try:
            import fugashi  # type: ignore[import-not-found]

            _tagger = fugashi.Tagger()
        except Exception:
            _tagger = None
        return _tagger


def _classify_char(ch: str) -> str:
    if KANJI_RE.match(ch):
        return "kanji"
    if HIRA_RE.match(ch):
        return "hira"
    if KATA_RE.match(ch) or ch in ("ー", "・"):
        return "kata"
    if ch.isdigit():
        return "num"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "latin"
    return "other"


def _scan_segments(text: str) -> list[JaSegment]:
    """Fallback tokenizer: runs of one character class become candidate words."""
    out: list[JaSegment] = []
    run = ""
    run_kind = ""

    def flush() -> None:
        nonlocal run, run_kind
        if not run:
            return
        word = run_kind in ("kanji", "hira", "kata", "latin", "num")
        out.append(JaSegment(run, word))
        run = ""
        run_kind = ""

    for ch in str(text or ""):
        kind = _classify_char(ch)
        if kind == "other":
            flush()
            out.append(JaSegment(ch, False))
            continue
        if run and kind != run_kind:
            flush()
        run_kind = kind
        run += ch
    flush()
    return out


def raw_segments(text: str) -> list[JaSegment]:
    """Split text into raw segments using fugashi when available, else the script scanner."""
    s = str(text or "")
    if not s:
        return []
    tagger = _get_tagger()
    if tagger is None:
        return _scan_segments(s)
    out: list[JaSegment] = []
    try:
        # MeCab/fugashi taggers are not safe to call concurrently from the hover-lookup
        # worker threads, so serialize tokenization with the short-lived shared lock.
        with _tagger_lock:
            raw_tokens = list(tagger(s))
        for tok in raw_tokens:
            piece = str(getattr(tok, "surface", "") or "")
            if not piece:
                continue
            feature = getattr(tok, "feature", None)
            pos1 = getattr(feature, "pos1", "")
            pos2 = getattr(feature, "pos2", "")
            conj_form = getattr(feature, "cForm", "")
            if not pos1:
                # UniDic feature objects normally expose the POS; fall back to symbols.
                try:
                    pos1 = str(feature[0])
                except Exception:
                    pos1 = ""
            if not pos2:
                try:
                    pos2 = str(feature[1])
                except Exception:
                    pos2 = ""
            pos1 = "" if pos1 == "*" else str(pos1 or "")
            pos2 = "" if pos2 == "*" else str(pos2 or "")
            conj_form = "" if conj_form in (None, "*") else str(conj_form)
            is_word = bool(piece.strip()) and pos1 not in ("補助記号", "記号", "空白", "")
            if pos1 == "":
                # A missing POS still leaves script-run words; make sure punctuation is not a word.
                is_word = bool(piece.strip()) and all(_classify_char(ch) != "other" for ch in piece)
            out.append(JaSegment(piece, is_word, pos1, pos2, conj_form))
    except Exception:
        return _scan_segments(s)
    return out or _scan_segments(s)


def _feature_reading(text: str, fields: tuple[str, ...]) -> str:
    """Join the requested UniDic feature (kana/pron) for every token in `text`."""
    s = str(text or "")
    if not s:
        return ""
    tagger = _get_tagger()
    if tagger is None:
        if is_kana_only(s):
            return to_hiragana(s)
        return ""
    out: list[str] = []
    try:
        with _tagger_lock:
            raw_tokens = list(tagger(s))
    except Exception:
        return ""
    for tok in raw_tokens:
        surface = str(getattr(tok, "surface", "") or "")
        feature = getattr(tok, "feature", None)
        value = ""
        for field in fields:
            candidate = str(getattr(feature, field, "") or "").strip()
            if candidate and candidate != "*":
                value = candidate
                break
        out.append(value or surface)
    return to_hiragana("".join(out))


def kana_reading(text: str) -> str:
    """Return the orthographic kana reading for Japanese text (e.g. 投げ捨てる -> なげすてる)."""
    return _feature_reading(text, ("kana", "lForm", "pron"))


def kana_pronunciation(text: str) -> str:
    """Return the spoken kana pronunciation (particles: は -> わ, へ -> え, を -> お)."""
    s = str(text or "").strip()
    if s in ("は", "へ", "を"):
        plain = {"は": "わ", "へ": "え", "を": "お"}[s]
    else:
        plain = ""
    tagger = _get_tagger()
    if tagger is None:
        return plain or (to_hiragana(s) if is_kana_only(s) else "")
    result = _feature_reading(s, ("pron", "kana", "lForm"))
    return result or plain


ABSORB_MAX_CHARS = 8
ABSORB_MAX_PARTS = 6


def _can_absorb_tail(base_text: str, tail: str) -> bool:
    """Fallback heuristic used only when no POS metadata is available."""
    s = str(base_text or "")
    if not s:
        return False
    # Without a morphological analyzer, only kanji-containing stems are safe to re-join;
    # kana-only words (あなた, もう, こと, ...) would otherwise swallow whole clauses.
    return has_kanji(s)


# Standalone function words that must never be attached to a preceding noun/stem in the
# no-POS fallback path (deinflect is permissive enough to accept 学生 + だった).
_FALLBACK_NON_ATTACHING = {
    "は", "が", "を", "に", "で", "と", "へ", "も", "の", "や", "か", "ね", "よ",
    "だ", "です", "だった", "でした", "だろう", "でしょう", "ます", "ました", "ません",
}


_INFLECTING_POS = ("動詞", "形容詞", "助動詞")
_CONNECTIVE_PARTICLES = ("て", "で")
_CONNECTIVE_SUFFIXES = ("ながら", "たり", "だり", "つつ")


def _can_attach_tail(last: JaSegment, nxt: JaSegment) -> bool:
    """Whether ``nxt`` is a conjugation tail belonging to the word ending at ``last``.

    UniDic splits conjugated words into a stem plus auxiliaries (食べ + まし + た,
    使っ + て + い + ます, 帰ら + なけれ + ば).  Only those grammatical continuations
    may be re-joined; particles, nouns, adverbs and independent verbs stay separate.
    """
    if not nxt.word or not nxt.pos1:
        return False
    form = last.conj_form

    if nxt.pos1 == "助動詞":
        if last.pos1 == "助動詞":
            # Auxiliary chains: まし + た, じゃっ + た, だっ + た.
            return form.startswith(("連用形", "未然形", "仮定形"))
        if last.pos1 in ("動詞", "形容詞"):
            # 食べ + ます / なけれ, 高かっ + た, 行っ + たら.
            return form.startswith(("連用形", "未然形"))
        return last.pos1 == "助詞" and last.pos2 == "接続助詞" and last.text in _CONNECTIVE_PARTICLES

    if nxt.pos1 == "助詞" and nxt.pos2 == "接続助詞":
        if nxt.text == "ば":
            # 行け + ば, なけれ + ば.
            return form.startswith("仮定形")
        if nxt.text in _CONNECTIVE_PARTICLES or nxt.text in _CONNECTIVE_SUFFIXES:
            # 食べ + て, 飲ん + で, 食べ + ながら, 行っ + たり.
            return form.startswith("連用形")
        return False

    if nxt.pos1 == "動詞" and nxt.pos2 == "非自立可能":
        # Subsidiary verbs directly after て/で: 使って + いる, 食べて + みる, 行って + しまう.
        return last.pos1 == "助詞" and last.pos2 == "接続助詞" and last.text in _CONNECTIVE_PARTICLES

    if nxt.pos1 == "形容詞" and nxt.pos2 == "非自立可能" and nxt.text in ("ない", "無い"):
        # 高く + ない (UniDic tags the negative ない as an adjective when it follows 連用形).
        return last.pos1 in ("動詞", "形容詞") and form.startswith("連用形")

    return False


def _segment_words_without_features(segs: list[JaSegment]) -> list[JaSegment]:
    """Conservative re-joining for the script-run fallback tokenizer."""
    out: list[JaSegment] = []
    i = 0
    while i < len(segs):
        seg = segs[i]
        if not seg.word:
            out.append(seg)
            i += 1
            continue
        merged = seg.text
        j = i + 1
        while j < len(segs):
            nxt = segs[j]
            if not nxt.word or not is_hiragana_only(nxt.text):
                break
            if nxt.text in _FALLBACK_NON_ATTACHING:
                break
            if len(merged) + len(nxt.text) > ABSORB_MAX_CHARS or (j - i + 1) > ABSORB_MAX_PARTS:
                break
            if not _can_absorb_tail(seg.text, nxt.text):
                break
            candidate = merged + nxt.text
            if not deinflect(candidate):
                break
            merged = candidate
            j += 1
        out.append(JaSegment(merged, True))
        i = j
    return out


def segment_words(text: str) -> list[JaSegment]:
    """Segment Japanese text and re-join conjugation tails into lookup words.

    With fugashi/UniDic metadata the merge is grammar-aware, so a sentence such as
    あなたはもういらない segments as あなた / は / もう / いらない instead of being
    swallowed into one long token.
    """
    segs = raw_segments(text)
    if not segs:
        return []
    if not any(seg.pos1 for seg in segs):
        return _segment_words_without_features(segs)

    out: list[JaSegment] = []
    i = 0
    while i < len(segs):
        seg = segs[i]
        if not seg.word or seg.pos1 not in _INFLECTING_POS:
            out.append(seg)
            i += 1
            continue

        merged = seg.text
        last = seg
        j = i + 1
        while j < len(segs):
            nxt = segs[j]
            if len(merged) + len(nxt.text) > ABSORB_MAX_CHARS or (j - i + 1) > ABSORB_MAX_PARTS:
                break
            if not _can_attach_tail(last, nxt):
                break
            merged += nxt.text
            last = nxt
            j += 1

        if j == i + 1:
            out.append(seg)
            i += 1
        else:
            out.append(JaSegment(merged, True, seg.pos1, seg.pos2, last.conj_form))
            i = j
    return out


def split_words(text: str) -> list[str]:
    words: list[str] = []
    for seg in segment_words(text):
        if not seg.word:
            continue
        normalized = normalize_word(seg.text)
        if normalized:
            words.append(normalized)
    return words


def count_words(text: str) -> int:
    return sum(1 for seg in segment_words(text) if seg.word)


# ==================== De-inflection ====================
U_ROW = {
    "あ": "う", "か": "く", "さ": "す", "た": "つ", "な": "ぬ", "は": "ふ", "ま": "む",
    "や": "ゆ", "ら": "る", "わ": "う", "が": "ぐ", "ざ": "ず", "だ": "づ", "ば": "ぶ",
    "ぱ": "ぷ",
    "い": "う", "き": "く", "し": "す", "ち": "つ", "に": "ぬ", "ひ": "ふ", "み": "む",
    "り": "る", "ぎ": "ぐ", "じ": "ず", "ぢ": "づ", "び": "ぶ", "ぴ": "ぷ",
    "え": "う", "け": "く", "せ": "す", "て": "つ", "ね": "ぬ", "へ": "ふ", "め": "む",
    "れ": "る", "げ": "ぐ", "ぜ": "ず", "で": "づ", "べ": "ぶ", "ぺ": "ぷ",
    "お": "う", "こ": "く", "そ": "す", "と": "つ", "の": "ぬ", "ほ": "ふ", "も": "む",
    "よ": "ゆ", "ろ": "る", "ご": "ぐ", "ぞ": "ず", "ど": "づ", "ぼ": "ぶ", "ぽ": "ぷ",
}
I_ROW = set("いきしちにひみりぎじびぴ")
E_ROW = set("えけせてねへめれげぜでべぺ")

# Suffixes that leave a stem behind: strip it, then resolve the stem.
STEM_RULES = [
    "ませんでしたら", "ませんでした", "ませんでしょう", "ましょう", "まして", "ません", "ました", "ます",
    "たくなかった", "たかったら", "たかった", "たくない", "たがる", "たい",
    "ていました", "ていません", "ています", "ている", "ていて", "てい",
    "ておきます", "ておいた", "ておく",
    "てしまった", "てしまいます", "てしまう",
    "てください", "てみました", "てみます", "てみた", "てみる", "てある", "てほしい",
    "でいました", "でいます", "でいる", "でいた", "でいて",
    "させられました", "させられた", "させられます", "させられる", "させます", "させた", "させる", "させて",
    "られました", "られた", "られます", "られる", "れました", "れた", "れます", "れて", "れる", "られ",
    "すぎます", "すぎた", "すぎる",
    "ちゃった", "じゃった", "ちゃいます", "ちゃって", "ちゃう", "じゃう",
    "なければ", "なきゃ", "なくて", "なかった", "なく", "ない",
    "ながら", "たり", "だり", "つつ", "たら", "なら",
    "て", "た",
]

# Suffixes that already produce a dictionary form on their own.
DICT_RULES = [
    ("かった", "い"),
    ("くなかった", "い"),
    ("くない", "い"),
    ("ければ", "い"),
    ("いでいます", "ぐ"),
    ("いでいました", "ぐ"),
    ("いています", "く"),
    ("いていました", "く"),
    ("行っています", "行く"),
    ("行っている", "行く"),
    ("行って", "行く"),
    ("行った", "行く"),
    ("いた", "く"),
    ("いて", "く"),
    ("いだ", "ぐ"),
    ("いで", "ぐ"),
    ("した", "す"),
    ("して", "す"),
    ("った", "う"),
    ("って", "う"),
    ("った", "つ"),
    ("って", "つ"),
    ("った", "る"),
    ("って", "る"),
    ("んだ", "む"),
    ("んで", "む"),
    ("んだ", "ぶ"),
    ("んで", "ぶ"),
    ("んだ", "ぬ"),
    ("んで", "ぬ"),
]


@dataclass(frozen=True, slots=True)
class _Rule:
    suffix: str
    replacement: str
    stem: bool


_RULES: list[_Rule] = []
for _suffix, _replacement in DICT_RULES:
    _RULES.append(_Rule(_suffix, _replacement, False))
for _suffix in STEM_RULES:
    _RULES.append(_Rule(_suffix, "", True))
_RULES.sort(key=lambda r: (-len(r.suffix), 1 if r.stem else 0))

_DEINFLECT_CACHE: dict[str, list[str]] = {}


def _is_plausible_stem(stem: str) -> bool:
    if not stem:
        return False
    last = stem[-1]
    if is_kana_only(last):
        return True
    if KANJI_RE.match(last):
        return count_kanji(stem) <= 1
    return False


def stem_candidates(stem: str) -> list[str]:
    out: list[str] = []
    if not _is_plausible_stem(stem):
        return out
    last = stem[-1]

    def push(value: str) -> None:
        if value and value not in out:
            out.append(value)

    if last == "し":
        push(stem + "する")
    if stem in ("さ", "し"):
        push("する")
    if stem in ("こ", "き"):
        push("くる")
    if stem in ("こ", "来"):
        push("来る")
    if last in ("っ", "ん") and len(stem) > 1:
        base = stem[:-1]
        if last == "っ":
            push(base + "う")
            push(base + "つ")
            push(base + "る")
        else:
            push(base + "む")
            push(base + "ぶ")
            push(base + "ぬ")

    if last in E_ROW:
        push(stem + "る")
        if U_ROW.get(last):
            push(stem[:-1] + U_ROW[last])
    elif last in I_ROW:
        if U_ROW.get(last):
            push(stem[:-1] + U_ROW[last])
        push(stem + "る")
        if last == "い" and len(stem) > 1:
            base = stem[:-1]
            push(base + "く")
            push(base + "ぐ")
    elif U_ROW.get(last):
        push(stem[:-1] + U_ROW[last])
    elif KANJI_RE.match(last) and count_kanji(stem) <= 1:
        push(stem + "る")
    return out


def deinflect(word: str, _out: list[str] | None = None, _depth: int = 0) -> list[str]:
    """Return dictionary-form candidates for a conjugated Japanese word."""
    root = _depth == 0
    if root:
        cached = _DEINFLECT_CACHE.get(word)
        if cached is not None:
            return list(cached)
    out = [] if _out is None else _out
    if not word or _depth > 3:
        return out

    def push(value: str) -> None:
        if value and value != word and value not in out:
            out.append(value)

    for rule in _RULES:
        if not word.endswith(rule.suffix):
            continue
        stem = word[: -len(rule.suffix)] + rule.replacement
        if rule.stem:
            for candidate in stem_candidates(stem):
                push(candidate)
            # Stacked endings: 食べさせられた -> 食べさせられ -> 食べ
            deinflect(stem, out, _depth + 1)
        else:
            push(stem)

    if root:
        if len(_DEINFLECT_CACHE) > 4000:
            _DEINFLECT_CACHE.clear()
        _DEINFLECT_CACHE[word] = list(out)
    return out


# ==================== Lookup text normalization ====================
def normalize_word(raw: str) -> str:
    s = str(raw or "")
    if not s:
        return ""
    s = _normalize_nfkc(s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    return EDGE_PUNCT_RE.sub("", s).strip()


def normalize_phrase(raw: str) -> str:
    s = _normalize_nfkc(str(raw or ""))
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return ""
    return EDGE_PUNCT_RE.sub("", s).strip()


def _normalize_nfkc(text: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFKC", text)


normalize_lookup_word = normalize_word


# ==================== Kana function words ====================
# Particles and auxiliary verbs are written in kana only, so a dictionary lookup for them
# returns unrelated homographs (は -> 刃, と -> 戸, した -> 下).  They are also the most
# common tokens in Japanese subtitles, so they get a built-in grammatical gloss.
GLOSSARY: dict[str, dict[str, object]] = {
    "は": {"pos": "助词", "meanings": ["提示主题（读作 wa）"]},
    "が": {"pos": "助词", "meanings": ["提示主语"]},
    "を": {"pos": "助词", "meanings": ["提示宾语"]},
    "に": {"pos": "助词", "meanings": ["时间、地点、方向、对象"]},
    "で": {"pos": "助词", "meanings": ["地点、手段、原因、材料"]},
    "と": {"pos": "助词", "meanings": ["和，与；引用"]},
    "も": {"pos": "助词", "meanings": ["也，都"]},
    "の": {"pos": "助词", "meanings": ["的；所属；名词化"]},
    "や": {"pos": "助词", "meanings": ["和……等（列举）"]},
    "か": {"pos": "助词", "meanings": ["疑问；或者"]},
    "ね": {"pos": "助词", "meanings": ["吧（确认、共感）"]},
    "よ": {"pos": "助词", "meanings": ["哟（提醒对方）"]},
    "へ": {"pos": "助词", "meanings": ["往，向"]},
    "から": {"pos": "助词", "meanings": ["从；因为"]},
    "まで": {"pos": "助词", "meanings": ["到……为止"]},
    "より": {"pos": "助词", "meanings": ["比；从"]},
    "だけ": {"pos": "助词", "meanings": ["只，仅仅"]},
    "しか": {"pos": "助词", "meanings": ["只（后接否定）"]},
    "など": {"pos": "助词", "meanings": ["等等"]},
    "ので": {"pos": "接续", "meanings": ["因为（客观原因）"]},
    "のに": {"pos": "接续", "meanings": ["却；为了"]},
    "けど": {"pos": "接续", "meanings": ["虽然（口语转折）"]},
    "けれど": {"pos": "接续", "meanings": ["虽然（转折）"]},
    "ながら": {"pos": "接续", "meanings": ["一边……一边……"]},
    "たり": {"pos": "接续", "meanings": ["……啦……啦（列举）"]},
    "だり": {"pos": "接续", "meanings": ["……啦……啦（列举）"]},
    "って": {"pos": "助词", "meanings": ["（口语）引用；说起"]},
    "ば": {"pos": "助词", "meanings": ["如果（假定形）"]},
    "な": {"pos": "助词", "meanings": ["不要（禁止）；感叹语气"]},
    "し": {"pos": "接续", "meanings": ["又……又……（并列理由）"]},
    "わ": {"pos": "助词", "meanings": ["（女性语气）"]},
    "ぞ": {"pos": "助词", "meanings": ["（强调语气）"]},
    "ぜ": {"pos": "助词", "meanings": ["（强调语气，男性）"]},
    "さ": {"pos": "助词", "meanings": ["（语气词）"]},
    "でも": {"pos": "接续", "meanings": ["但是；即使"]},
    "そして": {"pos": "接续", "meanings": ["然后，而且"]},
    "だ": {"pos": "助动词", "meanings": ["是（断定）"]},
    "です": {"pos": "助动词", "meanings": ["是（礼貌断定）"]},
    "だった": {"pos": "助动词", "meanings": ["是（过去断定）"]},
    "でした": {"pos": "助动词", "meanings": ["是（过去礼貌断定）"]},
    "だろう": {"pos": "助动词", "meanings": ["大概……吧"]},
    "でしょう": {"pos": "助动词", "meanings": ["大概……吧（礼貌）"]},
    "ます": {"pos": "助动词", "meanings": ["礼貌体助动词（です・ます体）"]},
    "ました": {"pos": "助动词", "meanings": ["……了（礼貌体过去）"]},
    "ません": {"pos": "助动词", "meanings": ["不……（礼貌体否定）"]},
    "ませんでした": {"pos": "助动词", "meanings": ["没有……（礼貌体过去否定）"]},
    "する": {"pos": "动词", "meanings": ["做，干；使……变成"]},
    "します": {"pos": "动词", "meanings": ["做（する的礼貌体）"]},
    "した": {"pos": "动词", "meanings": ["做了（する的过去式）"]},
    "して": {"pos": "动词", "meanings": ["做（する的て形）"]},
    "しない": {"pos": "动词", "meanings": ["不做（する的否定形）"]},
    "しよう": {"pos": "动词", "meanings": ["做吧（する的意志形）"]},
    "すれば": {"pos": "动词", "meanings": ["如果做（する的假定形）"]},
    "ある": {"pos": "动词", "meanings": ["有，在（无生命）"]},
    "あります": {"pos": "动词", "meanings": ["有（ある的礼貌体）"]},
    "あった": {"pos": "动词", "meanings": ["有过（ある的过去式）"]},
    "あって": {"pos": "动词", "meanings": ["有（ある的て形）"]},
    "いる": {"pos": "动词", "meanings": ["在，有（有生命）"]},
    "います": {"pos": "动词", "meanings": ["在（いる的礼貌体）"]},
    "いた": {"pos": "动词", "meanings": ["在过（いる的过去式）"]},
    "いて": {"pos": "动词", "meanings": ["在（いる的て形）"]},
    "なる": {"pos": "动词", "meanings": ["成为，变成"]},
    "なります": {"pos": "动词", "meanings": ["成为（なる的礼貌体）"]},
    "なった": {"pos": "动词", "meanings": ["变成了（なる的过去式）"]},
    "なって": {"pos": "动词", "meanings": ["变成（なる的て形）"]},
    "ない": {"pos": "形容词", "meanings": ["没有；不（否定）"]},
    "なかった": {"pos": "形容词", "meanings": ["没有……（过去否定）"]},
}


def lookup_glossary(raw: str) -> dict[str, object] | None:
    """Return a built-in grammar gloss for particles/auxiliary forms, or None."""
    word = normalize_word(raw)
    if not word:
        return None
    hit = GLOSSARY.get(word)
    if hit is None:
        return None
    return {"word": word, "pos": hit["pos"], "meanings": list(hit["meanings"])}  # type: ignore[arg-type]


__all__ = [
    "JaSegment",
    "GLOSSARY",
    "count_ja_chars",
    "count_kanji",
    "count_words",
    "deinflect",
    "detect_text_language",
    "has_kanji",
    "is_hiragana_only",
    "is_japanese_text",
    "is_kana_only",
    "kana_pronunciation",
    "kana_reading",
    "lookup_glossary",
    "normalize_lang",
    "normalize_lookup_word",
    "normalize_phrase",
    "normalize_word",
    "raw_segments",
    "segment_words",
    "split_words",
    "stem_candidates",
    "to_hiragana",
]

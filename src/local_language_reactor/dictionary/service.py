"""Multi-source English-to-Chinese dictionary, example sentences, pronunciation URLs, and line translation."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from local_language_reactor.config import LocalStore
from local_language_reactor.dictionary.lemmatizer import CONTRACTION_MAP, get_word_candidates
from local_language_reactor.dictionary.mini_dict import load_mini_dict

CACHE_VERSION = 2
MAX_EXAMPLES = 4
FETCH_TIMEOUT = 3.5

# 整句翻译（「中文译文」）的限流与失败退避参数。
LINE_CACHE_LIMIT = 800
LINE_FAIL_TTL = 90.0  # 某句取不到译文后，这段时间内不再重试
GOOGLE_COOLDOWN = 90.0  # Google 返回 429/403 后的冷却时间
MYMEMORY_COOLDOWN = 900.0  # MyMemory 返回 429 或配额用尽后的冷却时间
MYMEMORY_QUOTA_RE = re.compile(
    r"my\s*memory\s+warning|used all available free translations|quota", re.IGNORECASE
)
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

POS_TAG_SOURCE = (
    r"(?:n|v|vt|vi|adj|adv|prep|conj|pron|art|num|int|interj|aux|modal|abbr|contr|det|part|pl|prefix|suffix|link-v|comb)"
)
POS_GROUP_SOURCE = rf"{POS_TAG_SOURCE}(?:\.?\s*(?:&|\/)\s*{POS_TAG_SOURCE})*\."
POS_SPLIT_RE = re.compile(rf"(?<![a-zA-Z&/])(?={POS_GROUP_SOURCE}\s)", re.IGNORECASE)
POS_LINE_RE = re.compile(rf"^({POS_GROUP_SOURCE})\s*(.+)$", re.IGNORECASE)
CN_POS_PREFIX_RE = re.compile(r"^【([^】]+)】\s*(.+)$")

POS_NAME_MAP = {
    "noun": "n.",
    "verb": "v.",
    "adjective": "adj.",
    "adverb": "adv.",
    "preposition": "prep.",
    "conjunction": "conj.",
    "pronoun": "pron.",
    "interjection": "int.",
    "article": "art.",
    "abbreviation": "abbr.",
    "auxiliary": "aux.",
}


@dataclass(slots=True)
class MeaningGroup:
    pos: str
    meanings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExampleSentence:
    en: str
    en_rich: str
    cn: str = ""
    source: str = ""


@dataclass(slots=True)
class WordEntry:
    word: str
    lemma: str = ""
    contraction_note: str = ""
    phonetic: str = ""
    phonetic_us: str = ""
    phonetic_uk: str = ""
    audio_url: str = ""
    audio_us: str = ""
    audio_uk: str = ""
    chinese_meanings: list[MeaningGroup] = field(default_factory=list)
    chinese_summary: str = ""
    examples: list[ExampleSentence] = field(default_factory=list)
    source: str = "local"

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "v": CACHE_VERSION,
            "word": self.word,
            "lemma": self.lemma,
            "contractionNote": self.contraction_note,
            "phoneticUs": self.phonetic_us,
            "phoneticUk": self.phonetic_uk,
            "audioUs": self.audio_us,
            "audioUk": self.audio_uk,
            "chineseMeanings": [{"pos": m.pos, "meanings": m.meanings} for m in self.chinese_meanings],
            "chineseSummary": self.chinese_summary,
            "examples": [
                {"en": e.en, "enRich": e.en_rich, "cn": e.cn, "source": e.source}
                for e in self.examples
            ],
            "source": self.source,
            "cachedAt": int(time.time() * 1000),
        }

    @classmethod
    def from_cache_dict(cls, data: dict[str, Any], accent: str = "us") -> WordEntry:
        meanings = [
            MeaningGroup(pos=str(m.get("pos", "")), meanings=list(m.get("meanings", [])))
            for m in data.get("chineseMeanings", [])
            if isinstance(m, dict)
        ]
        examples = [
            ExampleSentence(
                en=str(e.get("en", "")),
                en_rich=str(e.get("enRich", e.get("en", ""))),
                cn=str(e.get("cn", "")),
                source=str(e.get("source", "")),
            )
            for e in data.get("examples", [])[:MAX_EXAMPLES]
            if isinstance(e, dict)
        ]
        word = str(data.get("word", ""))
        p_us = str(data.get("phoneticUs", ""))
        p_uk = str(data.get("phoneticUk", ""))
        a_us = str(data.get("audioUs", "")) or build_youdao_voice_url(word, "us")
        a_uk = str(data.get("audioUk", "")) or build_youdao_voice_url(word, "uk")
        is_uk = accent == "uk"
        return cls(
            word=word,
            lemma=str(data.get("lemma", "")),
            contraction_note=str(data.get("contractionNote", "")),
            phonetic=(p_uk if is_uk else p_us) or p_us or p_uk,
            phonetic_us=p_us,
            phonetic_uk=p_uk,
            audio_url=(a_uk if is_uk else a_us) or build_youdao_voice_url(word, accent),
            audio_us=a_us,
            audio_uk=a_uk,
            chinese_meanings=meanings,
            chinese_summary=str(data.get("chineseSummary", "")),
            examples=examples,
            source="cache",
        )


def format_ipa(raw: str) -> str:
    clean = str(raw or "").strip().strip("/")
    return f"/{clean}/" if clean else ""


def build_youdao_voice_url(word: str, accent: str = "us") -> str:
    voice_type = 1 if accent == "uk" else 2
    return f"https://dict.youdao.com/dictvoice?audio={quote(word)}&type={voice_type}"


def _split_meanings_outside_parens(text: str) -> list[str]:
    result: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch in "(（[【":
            depth += 1
            buf.append(ch)
        elif ch in ")）]】":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in "；;" and depth == 0:
            part = "".join(buf).strip()
            if part:
                result.append(part)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        result.append(tail)
    return result


def parse_meaning_line(raw: str, fallback_pos: str = "") -> MeaningGroup | None:
    trimmed = re.sub(r"[；;]+$", "", str(raw or "").strip())
    if not trimmed:
        return None
    m = POS_LINE_RE.match(trimmed)
    if m:
        pos = re.sub(r"\s+", "", m.group(1)).lower()
        body = m.group(2)
    else:
        cn_m = CN_POS_PREFIX_RE.match(trimmed)
        if cn_m:
            pos = cn_m.group(1).strip()
            body = cn_m.group(2)
        else:
            pos = fallback_pos.strip().lower()
            body = trimmed
    meanings = _split_meanings_outside_parens(body)
    return MeaningGroup(pos=pos, meanings=meanings) if meanings else None


def parse_youdao_explain(explain: str) -> list[MeaningGroup]:
    if not explain:
        return []
    groups: list[MeaningGroup] = []
    for seg in POS_SPLIT_RE.split(explain):
        parsed = parse_meaning_line(seg)
        if parsed:
            groups.append(parsed)
    return merge_meaning_groups(groups)


def merge_meaning_groups(groups: list[MeaningGroup]) -> list[MeaningGroup]:
    merged: list[MeaningGroup] = []
    by_pos: dict[str, MeaningGroup] = {}
    for g in groups:
        key = g.pos.lower()
        if key not in by_pos:
            copy_g = MeaningGroup(pos=g.pos, meanings=[])
            by_pos[key] = copy_g
            merged.append(copy_g)
        target = by_pos[key]
        for m in g.meanings:
            if m and m not in target.meanings:
                target.meanings.append(m)
    return merged


def _strip_tags(raw: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", str(raw or ""))).strip()


def _sanitize_highlight_html(raw: str) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    parts = re.split(r"(</?b\b[^>]*>)", text, flags=re.IGNORECASE)
    depth = 0
    out: list[str] = []
    for part in parts:
        if re.match(r"^<b\b[^>]*>$", part, re.IGNORECASE):
            if depth == 0:
                out.append("<b>")
            depth += 1
        elif re.match(r"^<\/b\b[^>]*>$", part, re.IGNORECASE):
            if depth > 0:
                depth -= 1
                if depth == 0:
                    out.append("</b>")
        else:
            out.append(re.sub(r"<[^>]+>", "", part))
    if depth > 0:
        out.append("</b>")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def _sanitize_translation(raw: Any) -> str:
    """Normalize a translated line and reject anything that is not real Chinese output."""
    text = str(raw or "").strip()
    if not text or MYMEMORY_QUOTA_RE.search(text) or not CJK_RE.search(text):
        return ""
    return re.sub(r"\s+", " ", text)


class DictionaryService:
    """Thread-safe English-Chinese dictionary & translation service with local persistence."""

    def __init__(self, store: LocalStore) -> None:
        self.store = store
        self._mem_cache: dict[str, dict[str, Any]] = {}
        self._persisted_cache: dict[str, Any] = store.load_dict_cache()
        self._line_cache: dict[str, str] = {}
        self._line_fail_until: dict[str, float] = {}
        self._line_inflight: set[str] = set()
        self._line_lock = threading.Lock()
        self._google_cooldown_until: float = 0.0
        self._mymemory_cooldown_until: float = 0.0
        self._mini_dict = load_mini_dict()
        self._client = httpx.Client(
            timeout=FETCH_TIMEOUT,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LocalLanguageReactor/1.0"},
        )

    def _lookup_mini_dict(self, candidates: list[str]) -> dict[str, Any] | None:
        for cand in candidates:
            row = self._mini_dict.get(cand)
            if isinstance(row, list) and len(row) >= 3:
                return {
                    "matched_word": cand,
                    "phonetic_us": format_ipa(row[0]),
                    "phonetic_uk": format_ipa(row[1]),
                    "chinese_meanings": parse_youdao_explain(row[2]),
                    "chinese_summary": row[2],
                }
        return None

    def _fetch_json(self, url: str) -> Any:
        is_google = "translate.googleapis.com" in url
        is_mymemory = "mymemory.translated.net" in url
        if is_google and time.monotonic() < self._google_cooldown_until:
            return None
        if is_mymemory and time.monotonic() < self._mymemory_cooldown_until:
            return None
        try:
            resp = self._client.get(url)
            if resp.status_code == 200:
                return resp.json()
            if is_google and resp.status_code in (429, 403):
                self._google_cooldown_until = time.monotonic() + GOOGLE_COOLDOWN
            elif is_mymemory and resp.status_code in (429, 403, 503):
                self._mymemory_cooldown_until = time.monotonic() + MYMEMORY_COOLDOWN
        except Exception:
            return None
        return None

    def _fetch_youdao_detail(self, word: str) -> dict[str, Any] | None:
        dicts_param = quote(
            json.dumps({"count": 99, "dicts": [["ec", "expand_ec", "blng_sents_part", "simple", "web_trans"]]})
        )
        url = f"https://dict.youdao.com/jsonapi?q={quote(word)}&jsonversion=2&client=mobile&dicts={dicts_param}"
        data = self._fetch_json(url)
        if not isinstance(data, dict):
            return None

        ec_list = data.get("ec", {}).get("word", [])
        ec_word = ec_list[0] if isinstance(ec_list, list) and ec_list else {}
        simple_list = data.get("simple", {}).get("word", [])
        simple_word = simple_list[0] if isinstance(simple_list, list) and simple_list else {}

        raw_groups: list[MeaningGroup] = []
        for tr_group in ec_word.get("trs", []) if isinstance(ec_word, dict) else []:
            fallback_pos = str(tr_group.get("pos", "")).strip()
            for tr_item in tr_group.get("tr", []):
                i_val = tr_item.get("l", {}).get("i", [])
                lines = i_val if isinstance(i_val, list) else ([i_val] if isinstance(i_val, str) else [])
                for line in lines:
                    parsed = parse_meaning_line(line, fallback_pos)
                    if parsed:
                        raw_groups.append(parsed)

        chinese_meanings = merge_meaning_groups(raw_groups)

        # Web translations fallback
        web_meanings: list[MeaningGroup] = []
        web_list = data.get("web_trans", {}).get("web-translation", [])
        if isinstance(web_list, list) and web_list:
            exact = [item for item in web_list if str(item.get("key", "")).lower() == word.lower()]
            targets = exact if exact else web_list[:1]
            vals: list[str] = []
            for item in targets:
                for t in item.get("trans", []):
                    v = str(t.get("value", "")).strip()
                    if v and v not in vals:
                        vals.append(v)
            if vals:
                web_meanings.append(MeaningGroup(pos="网络", meanings=vals))

        # Bilingual examples
        examples: list[ExampleSentence] = []
        seen_en: set[str] = set()

        def add_example(en: str, en_rich: str, cn: str, source: str) -> None:
            if len(examples) >= MAX_EXAMPLES or not en:
                return
            key = re.sub(r"[^a-z0-9]", "", en.lower())
            if not key or key in seen_en:
                return
            seen_en.add(key)
            examples.append(ExampleSentence(en=en, en_rich=en_rich or en, cn=cn, source=source))

        blng_pairs = data.get("blng_sents_part", {}).get("sentence-pair", [])
        if isinstance(blng_pairs, list):
            for pair in blng_pairs:
                en = _strip_tags(pair.get("sentence") or pair.get("sentence-eng") or "")
                en_rich = _sanitize_highlight_html(pair.get("sentence-eng") or pair.get("sentence") or en)
                add_example(en, en_rich, str(pair.get("sentence-translation", "")).strip(), str(pair.get("source", "")).strip())

        if len(examples) < MAX_EXAMPLES:
            expand_list = data.get("expand_ec", {}).get("word", [])
            trans_list = expand_list[0].get("transList", []) if isinstance(expand_list, list) and expand_list else []
            for item in trans_list:
                for s in item.get("content", {}).get("sents", []):
                    en = _strip_tags(s.get("sentSpeech") or s.get("sentOrig") or "")
                    en_rich = _sanitize_highlight_html(s.get("sentOrig") or s.get("sentSpeech") or en)
                    add_example(en, en_rich, str(s.get("sentTrans", "")).strip(), str(s.get("source", "")).strip())

        p_us = format_ipa(ec_word.get("usphone") or simple_word.get("usphone") or "")
        p_uk = format_ipa(ec_word.get("ukphone") or simple_word.get("ukphone") or "")

        if not chinese_meanings and not web_meanings and not examples and not p_us and not p_uk:
            return None

        return {
            "phonetic_us": p_us,
            "phonetic_uk": p_uk,
            "chinese_meanings": chinese_meanings,
            "web_meanings": web_meanings,
            "examples": examples,
        }

    def _fetch_google_dict(self, text: str, is_single_word: bool = True) -> dict[str, Any] | None:
        if not is_single_word:
            url = (
                "https://translate.googleapis.com/translate_a/single"
                f"?client=gtx&sl=en&tl=zh-CN&dt=t&q={quote(text)}"
            )
            data = self._fetch_json(url)
            if not isinstance(data, list) or not data or not isinstance(data[0], list):
                return None
            translation = "".join(str(part[0]) for part in data[0] if isinstance(part, list) and part and part[0]).strip()
            return {"translation": translation, "chinese_meanings": [], "examples": []} if translation else None

        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl=en&tl=zh-CN&dj=1&dt=t&dt=bd&dt=ex&q={quote(text)}"
        )
        data = self._fetch_json(url)
        if not isinstance(data, dict):
            return None
        translation = "".join(str(s.get("trans", "")) for s in data.get("sentences", []) if isinstance(s, dict)).strip()
        meanings: list[MeaningGroup] = []
        for group in data.get("dict", []):
            pos_raw = str(group.get("pos", "")).lower()
            pos = POS_NAME_MAP.get(pos_raw, f"{pos_raw}." if pos_raw else "")
            terms = [str(t).strip() for t in group.get("terms", []) if isinstance(t, str) and t.strip()]
            if terms:
                meanings.append(MeaningGroup(pos=pos, meanings=terms))

        examples: list[ExampleSentence] = []
        for ex in data.get("examples", {}).get("example", []):
            raw_html = str(ex.get("text", ""))
            en = _strip_tags(raw_html)
            if en and len(examples) < MAX_EXAMPLES:
                examples.append(ExampleSentence(en=en, en_rich=_sanitize_highlight_html(raw_html) or en))

        if not translation and not meanings and not examples:
            return None
        return {
            "translation": translation,
            "chinese_meanings": merge_meaning_groups(meanings),
            "examples": examples,
        }

    def _fetch_dictionary_api(self, word: str) -> dict[str, Any] | None:
        data = self._fetch_json(f"https://api.dictionaryapi.dev/api/v2/entries/en/{quote(word)}")
        if not isinstance(data, list) or not data:
            return None
        first = data[0]
        p_us = p_uk = a_us = a_uk = fb_p = fb_a = ""
        fb_p = format_ipa(first.get("phonetic", ""))
        for p in first.get("phonetics", []):
            text = format_ipa(p.get("text", ""))
            audio = str(p.get("audio", "")).strip()
            if audio.startswith("//"):
                audio = "https:" + audio
            if text and not fb_p:
                fb_p = text
            if audio and not fb_a:
                fb_a = audio
            la = audio.lower()
            if "-us" in la or "_us" in la:
                p_us = p_us or text
                a_us = a_us or audio
            elif "-uk" in la or "-gb" in la or "_uk" in la:
                p_uk = p_uk or text
                a_uk = a_uk or audio

        examples: list[ExampleSentence] = []
        for m in first.get("meanings", []):
            for d in m.get("definitions", []):
                ex_raw = d.get("example")
                if ex_raw and len(examples) < MAX_EXAMPLES:
                    en = _strip_tags(ex_raw)
                    if en:
                        examples.append(ExampleSentence(en=en, en_rich=en))
        return {
            "matched_word": str(first.get("word", word)),
            "phonetic_us": p_us or fb_p,
            "phonetic_uk": p_uk or fb_p,
            "audio_us": a_us or fb_a,
            "audio_uk": a_uk or fb_a,
            "examples": examples,
        }

    def _fetch_mymemory(self, text: str) -> str:
        data = self._fetch_json(f"https://api.mymemory.translated.net/get?q={quote(text)}&langpair=en|zh-CN")
        if not isinstance(data, dict):
            return ""
        payload = data.get("responseData")
        translated = payload.get("translatedText", "") if isinstance(payload, dict) else ""
        if not isinstance(translated, str):
            return ""
        translated = translated.strip()
        if MYMEMORY_QUOTA_RE.search(translated):
            # 配额用尽时仍然返回 200，但正文是一条英文警告，绝不能当成译文显示。
            self._mymemory_cooldown_until = time.monotonic() + MYMEMORY_COOLDOWN
            return ""
        return "" if translated.lower() == text.lower() else translated

    def lookup_word(self, raw_word: str, accent: str = "us") -> WordEntry | None:
        clean = re.sub(r"^[^a-zA-Z]+|[^a-zA-Z]+$", "", str(raw_word or "").replace("’", "'").strip()).lower()
        if not clean:
            return None

        if clean in self._mem_cache:
            return WordEntry.from_cache_dict(self._mem_cache[clean], accent)

        persisted = self._persisted_cache.get(clean)
        if isinstance(persisted, dict) and persisted.get("v") == CACHE_VERSION and persisted.get("chineseSummary"):
            self._mem_cache[clean] = persisted
            return WordEntry.from_cache_dict(persisted, accent)

        candidates = get_word_candidates(clean)
        local_hit = self._lookup_mini_dict(candidates)
        is_contraction = clean in CONTRACTION_MAP

        youdao_res = self._fetch_youdao_detail(clean)
        google_res = self._fetch_google_dict(clean, is_single_word=True)
        resolved_lemma = ""

        if not is_contraction and len(candidates) > 1 and (
            not youdao_res or not youdao_res["chinese_meanings"] or not youdao_res["examples"]
        ):
            lemma = candidates[1]
            lemma_yd = self._fetch_youdao_detail(lemma)
            if lemma_yd:
                if not youdao_res or not youdao_res["chinese_meanings"]:
                    if lemma_yd["chinese_meanings"]:
                        resolved_lemma = lemma
                        youdao_res = {
                            "phonetic_us": youdao_res["phonetic_us"] if youdao_res else "",
                            "phonetic_uk": youdao_res["phonetic_uk"] if youdao_res else "",
                            "chinese_meanings": lemma_yd["chinese_meanings"],
                            "web_meanings": (youdao_res or {}).get("web_meanings") or lemma_yd["web_meanings"],
                            "examples": (youdao_res or {}).get("examples") or lemma_yd["examples"],
                        }
                elif not youdao_res["examples"] and lemma_yd["examples"]:
                    youdao_res["examples"] = lemma_yd["examples"]

        chinese_meanings: list[MeaningGroup] = []
        if youdao_res and youdao_res["chinese_meanings"]:
            chinese_meanings = youdao_res["chinese_meanings"]
        elif is_contraction and local_hit and local_hit["matched_word"] == clean and local_hit["chinese_meanings"]:
            chinese_meanings = local_hit["chinese_meanings"]
        elif google_res and google_res["chinese_meanings"]:
            chinese_meanings = google_res["chinese_meanings"]
        elif youdao_res and youdao_res["web_meanings"]:
            chinese_meanings = youdao_res["web_meanings"]
        elif local_hit and local_hit["chinese_meanings"]:
            chinese_meanings = local_hit["chinese_meanings"]

        fallback_cn = ""
        if not chinese_meanings:
            if google_res and google_res.get("translation") and google_res["translation"].lower() != clean:
                fallback_cn = google_res["translation"]
                chinese_meanings = [MeaningGroup(pos="", meanings=[fallback_cn])]
            else:
                mm = self._fetch_mymemory(clean)
                if mm:
                    fallback_cn = mm
                    chinese_meanings = [MeaningGroup(pos="", meanings=[mm])]

        examples = (
            youdao_res["examples"]
            if youdao_res and youdao_res["examples"]
            else (google_res["examples"] if google_res and google_res["examples"] else [])
        )

        dict_api_res = None
        if not chinese_meanings or not examples:
            dict_api_res = self._fetch_dictionary_api(resolved_lemma or clean)
            if not examples and dict_api_res and dict_api_res["examples"]:
                examples = dict_api_res["examples"]

        contraction_note = CONTRACTION_MAP.get(clean, "")
        if not resolved_lemma and local_hit and local_hit["matched_word"] != clean:
            resolved_lemma = local_hit["matched_word"]

        local_exact = bool(local_hit and local_hit["matched_word"] == clean)
        dict_exact = bool(dict_api_res and dict_api_res["matched_word"].lower() == clean)

        p_us = (
            (youdao_res or {}).get("phonetic_us")
            or (local_hit["phonetic_us"] if local_exact else "")
            or (dict_api_res["phonetic_us"] if dict_exact else "")
            or ((dict_api_res or {}).get("phonetic_us") if not resolved_lemma else "")
            or ((local_hit or {}).get("phonetic_us") if not resolved_lemma else "")
            or ""
        )
        p_uk = (
            (youdao_res or {}).get("phonetic_uk")
            or (local_hit["phonetic_uk"] if local_exact else "")
            or (dict_api_res["phonetic_uk"] if dict_exact else "")
            or ((dict_api_res or {}).get("phonetic_uk") if not resolved_lemma else "")
            or ((local_hit or {}).get("phonetic_uk") if not resolved_lemma else "")
            or ""
        )
        a_us = (dict_api_res["audio_us"] if dict_exact else "") or build_youdao_voice_url(clean, "us")
        a_uk = (dict_api_res["audio_uk"] if dict_exact else "") or build_youdao_voice_url(clean, "uk")

        if chinese_meanings:
            summary = " | ".join(
                f"{m.pos + ' ' if m.pos else ''}{'；'.join(m.meanings)}" for m in chinese_meanings
            )
        else:
            summary = fallback_cn or (local_hit["chinese_summary"] if local_hit else "")

        source = "online" if (youdao_res or google_res or dict_api_res) else ("local" if local_hit else "fallback")
        is_uk = accent == "uk"
        entry = WordEntry(
            word=clean,
            lemma=resolved_lemma if resolved_lemma and resolved_lemma != clean else "",
            contraction_note=contraction_note,
            phonetic=(p_uk if is_uk else p_us) or p_us or p_uk,
            phonetic_us=p_us,
            phonetic_uk=p_uk,
            audio_url=(a_uk if is_uk else a_us) or build_youdao_voice_url(clean, accent),
            audio_us=a_us,
            audio_uk=a_uk,
            chinese_meanings=chinese_meanings,
            chinese_summary=summary or "未找到中文释义（可尝试联网或切换词根）",
            examples=examples[:MAX_EXAMPLES],
            source=source,
        )

        if summary:
            cache_dict = entry.to_cache_dict()
            self._mem_cache[clean] = cache_dict
            self._persisted_cache[clean] = cache_dict
            self.store.save_dict_cache(self._persisted_cache)

        return entry

    def translate_line(self, text: str) -> str:
        clean = str(text or "").strip()
        if not clean:
            return ""

        cached = self._line_cache.get(clean)
        if cached:
            return cached
        now = time.monotonic()
        if now < self._line_fail_until.get(clean, 0.0):
            return ""
        if now < self._google_cooldown_until and now < self._mymemory_cooldown_until:
            # 两个翻译源都在冷却期：本次不发请求，也不记失败，冷却结束后自然重试。
            return ""

        # 字幕每帧都会调用一次翻译；同一句必须有闸门，否则请求失败后会在每一帧
        # 重新发起一个线程，几秒内就被 Google/MyMemory 限流，之后整段视频再无译文。
        with self._line_lock:
            if clean in self._line_inflight:
                return ""
            self._line_inflight.add(clean)
        try:
            google_res = self._fetch_google_dict(clean, is_single_word=False)
            translated = _sanitize_translation(google_res["translation"]) if google_res else ""
            if not translated:
                translated = _sanitize_translation(self._fetch_mymemory(clean))
            if translated:
                if len(self._line_cache) >= LINE_CACHE_LIMIT:
                    first_key = next(iter(self._line_cache))
                    self._line_cache.pop(first_key, None)
                self._line_cache[clean] = translated
                self._line_fail_until.pop(clean, None)
            else:
                self._line_fail_until[clean] = time.monotonic() + LINE_FAIL_TTL
                self._prune_line_failures()
            return translated
        finally:
            with self._line_lock:
                self._line_inflight.discard(clean)

    def _prune_line_failures(self) -> None:
        if len(self._line_fail_until) <= 512:
            return
        now = time.monotonic()
        expired = [key for key, until in list(self._line_fail_until.items()) if until <= now]
        for key in expired:
            self._line_fail_until.pop(key, None)
        while len(self._line_fail_until) > 512:
            self._line_fail_until.pop(next(iter(self._line_fail_until)), None)

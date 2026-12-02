"""English inflection and contraction lemmatizer."""

from __future__ import annotations

CONTRACTION_MAP: dict[str, str] = {
    "ain't": "am not / is not",
    "aren't": "are not",
    "can't": "cannot",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "he'd": "he would / he had",
    "he'll": "he will",
    "he's": "he is / he has",
    "i'd": "I would / I had",
    "i'll": "I will",
    "i'm": "I am",
    "i've": "I have",
    "isn't": "is not",
    "it'd": "it would",
    "it'll": "it will",
    "it's": "it is / it has",
    "let's": "let us",
    "mightn't": "might not",
    "mustn't": "must not",
    "shan't": "shall not",
    "she'd": "she would / she had",
    "she'll": "she will",
    "she's": "she is / she has",
    "shouldn't": "should not",
    "that's": "that is / that has",
    "there's": "there is / there has",
    "they'd": "they would / they had",
    "they'll": "they will",
    "they're": "they are",
    "they've": "they have",
    "wasn't": "was not",
    "we'd": "we would / we had",
    "we'll": "we will",
    "we're": "we are",
    "we've": "we have",
    "weren't": "were not",
    "what's": "what is / what has",
    "where's": "where is",
    "who's": "who is / who has",
    "won't": "will not",
    "wouldn't": "would not",
    "you'd": "you would / you had",
    "you'll": "you will",
    "you're": "you are",
    "you've": "you have",
}

IRREGULAR_LEMMAS: dict[str, str] = {
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "been": "be",
    "being": "be",
    "has": "have",
    "had": "have",
    "having": "have",
    "does": "do",
    "did": "do",
    "done": "do",
    "doing": "do",
    "goes": "go",
    "went": "go",
    "gone": "go",
    "going": "go",
    "says": "say",
    "said": "say",
    "saw": "see",
    "seen": "see",
    "came": "come",
    "coming": "come",
    "took": "take",
    "taken": "take",
    "taking": "take",
    "made": "make",
    "making": "make",
    "knew": "know",
    "known": "know",
    "thought": "think",
    "got": "get",
    "gotten": "get",
    "getting": "get",
    "gave": "give",
    "given": "give",
    "giving": "give",
    "found": "find",
    "told": "tell",
    "felt": "feel",
    "became": "become",
    "becoming": "become",
    "left": "leave",
    "leaving": "leave",
    "brought": "bring",
    "began": "begin",
    "begun": "begin",
    "beginning": "begin",
    "kept": "keep",
    "held": "hold",
    "wrote": "write",
    "written": "write",
    "writing": "write",
    "stood": "stand",
    "heard": "hear",
    "meant": "mean",
    "met": "meet",
    "ran": "run",
    "running": "run",
    "paid": "pay",
    "sat": "sit",
    "sitting": "sit",
    "spoke": "speak",
    "spoken": "speak",
    "led": "lead",
    "grew": "grow",
    "grown": "grow",
    "lost": "lose",
    "losing": "lose",
    "fell": "fall",
    "fallen": "fall",
    "sent": "send",
    "built": "build",
    "understood": "understand",
    "drew": "draw",
    "drawn": "draw",
    "broke": "break",
    "broken": "break",
    "spent": "spend",
    "rose": "rise",
    "risen": "rise",
    "drove": "drive",
    "driven": "drive",
    "driving": "drive",
    "bought": "buy",
    "wore": "wear",
    "worn": "wear",
    "chose": "choose",
    "chosen": "choose",
    "ate": "eat",
    "eaten": "eat",
    "drank": "drink",
    "drunk": "drink",
    "slept": "sleep",
    "caught": "catch",
    "taught": "teach",
    "fought": "fight",
    "forgot": "forget",
    "forgotten": "forget",
    "forgave": "forgive",
    "forgiven": "forgive",
    "hidden": "hide",
    "hid": "hide",
    "swam": "swim",
    "swum": "swim",
    "flew": "fly",
    "flown": "fly",
    "threw": "throw",
    "thrown": "throw",
    "sang": "sing",
    "sung": "sing",
    "rang": "ring",
    "rung": "ring",
    "shook": "shake",
    "shaken": "shake",
    "stole": "steal",
    "stolen": "steal",
    "woke": "wake",
    "woken": "wake",
    "better": "good",
    "best": "good",
    "worse": "bad",
    "worst": "bad",
    "more": "much",
    "most": "much",
    "less": "little",
    "least": "little",
    "further": "far",
    "furthest": "far",
    "farther": "far",
    "farthest": "far",
    "children": "child",
    "men": "man",
    "women": "woman",
    "people": "person",
    "mice": "mouse",
    "feet": "foot",
    "teeth": "tooth",
    "geese": "goose",
}


def get_word_candidates(raw_word: str) -> list[str]:
    """Return ordered dictionary lookup candidates from surface form to base lemma."""
    clean = str(raw_word or "").replace("’", "'").strip().lower()
    if not clean:
        return []

    candidates: list[str] = []

    def add(word: str) -> None:
        if word and word not in candidates:
            candidates.append(word)

    add(clean)

    if clean in IRREGULAR_LEMMAS:
        add(IRREGULAR_LEMMAS[clean])

    # Contraction root extraction
    if "'" in clean:
        if clean.endswith("n't"):
            stem = clean[:-3]
            if clean == "can't":
                add("can")
            elif clean == "won't":
                add("will")
            elif clean == "shan't":
                add("shall")
            else:
                add(stem)
        elif clean.endswith("'s"):
            add(clean[:-2])
        elif clean.endswith(("'re", "'ve", "'ll")):
            add(clean[:-3])
        elif clean.endswith(("'d", "'m")):
            add(clean[:-2])

    # Plural / verb / adjective inflections
    if len(clean) > 4 and clean.endswith("ies"):
        add(clean[:-3] + "y")
    if len(clean) > 4 and clean.endswith("ves"):
        add(clean[:-3] + "f")
        add(clean[:-3] + "fe")
    if len(clean) > 3 and clean.endswith("es"):
        add(clean[:-2])
        add(clean[:-1])
    if len(clean) > 2 and clean.endswith("s") and not clean.endswith(("ss", "us", "is")):
        add(clean[:-1])

    if len(clean) > 4 and clean.endswith("ied"):
        add(clean[:-3] + "y")
    if len(clean) > 3 and clean.endswith("ed"):
        stem = clean[:-2]
        add(stem)
        add(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            add(stem[:-1])

    if len(clean) > 4 and clean.endswith("ing"):
        stem = clean[:-3]
        if stem.endswith("y"):
            add(stem[:-1] + "ie")
        add(stem)
        add(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            add(stem[:-1])

    if len(clean) > 4 and clean.endswith("ier"):
        add(clean[:-3] + "y")
    if len(clean) > 3 and clean.endswith("er"):
        stem = clean[:-2]
        add(stem)
        add(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            add(stem[:-1])

    if len(clean) > 5 and clean.endswith("iest"):
        add(clean[:-4] + "y")
    if len(clean) > 4 and clean.endswith("est"):
        stem = clean[:-3]
        add(stem)
        add(stem + "e")
        if len(stem) >= 3 and stem[-1] == stem[-2]:
            add(stem[:-1])

    if len(clean) > 4 and clean.endswith("ily"):
        add(clean[:-3] + "y")
    if len(clean) > 3 and clean.endswith("ly"):
        add(clean[:-2])
        add(clean[:-2] + "e")

    return candidates

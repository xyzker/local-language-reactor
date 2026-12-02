"""Offline core English-Chinese dictionary backed by mini_dict.json."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA_PATH = Path(__file__).with_name("mini_dict.json")


@lru_cache(maxsize=1)
def load_mini_dict() -> dict[str, list[str]]:
    """Load the compact offline dictionary mapping word -> [ipa_us, ipa_uk, explain]."""
    try:
        raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return raw
    except Exception:
        pass
    return {}

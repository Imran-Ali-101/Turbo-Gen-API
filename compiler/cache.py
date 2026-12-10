"""
In-process LRU cache for compiled rules.

Keyed by sha256(normalized text + COMPILER_VERSION + KEYWORD_TABLE_VERSION).
Values are deep-copied on both put and get so callers (which normalise the
rule id, for example) can never mutate a cached entry.
"""

import copy
import hashlib
import threading
import unicodedata
from collections import OrderedDict
from typing import Any, Optional

COMPILER_VERSION = "1.0.0"
KEYWORD_TABLE_VERSION = "2026-12-10"  # date of rule_language.txt


def _normalize_text(text: str) -> str:
    # NFC normalisation + strip. Inner spacing is significant (quoted
    # strings preserve spacing), so it is deliberately kept.
    return unicodedata.normalize("NFC", text).strip()


class LRUCache:
    def __init__(self, maxsize: int = 256):
        self.maxsize = maxsize
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def _make_key(self, text: str) -> str:
        normalized = _normalize_text(text)
        combined = f"{normalized}|{COMPILER_VERSION}|{KEYWORD_TABLE_VERSION}"
        return hashlib.sha256(combined.encode("utf-8")).hexdigest()

    def get(self, text: str) -> Optional[Any]:
        key = self._make_key(text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return copy.deepcopy(self._cache[key])
        return None

    def put(self, text: str, value: Any) -> None:
        key = self._make_key(text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                while self._cache and len(self._cache) >= self.maxsize:
                    self._cache.popitem(last=False)
            self._cache[key] = copy.deepcopy(value)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


_cache = LRUCache()


def get(text: str) -> Optional[Any]:
    return _cache.get(text)


def put(text: str, value: Any) -> None:
    _cache.put(text, value)


def clear() -> None:
    _cache.clear()
